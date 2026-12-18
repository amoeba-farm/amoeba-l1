// Part of auth.cuh, included only from there (inside namespace tc::auth).
// Admission and control codes, root cursors, nonce windows, sessions and the lazy Ed25519 key tables
// (TC_CB_LAZY_KEY_TABLES), a session's scheme, the Merkle authority (TC_AUTH_MERKLE_AUTHORITY), results,
// receipts and cash records, and the genesis.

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
  // OPEN (docs/keys-and-identity.md): the key's two KEY parts are not both pending
  // here, or they do not join to a key with the named hash (the parts are then dropped). No position.
  KEY_INCOMPLETE,
  // OPEN of an account slot that has a key (a genesis root, or one opened before). No position.
  ACCOUNT_TAKEN,
  // 18 is BUSY, the leader's own reply code (core_b_external_api_source.cuh), never an admission.
  // A scheme the market does not accept (docs/keys-and-identity.md): GRANT_KEYED naming 0x00,
  // 0x03, 0x04 or any other byte; and, since the deprecation effects (docs/keys-and-identity.md), a grant
  // of a deprecated session scheme (GRANT is Ed25519's), a request of a session of a deprecated scheme, and with Falcon
  // deprecated every request of a Falcon-only root, OPEN and OPEN_PAIR, and a ROOT_CHANGE to a Falcon-only pair. No
  // position, no nonce used.
  SCHEME_REFUSED = 19,
  // An SLH_PART that names no open backup context of its account, another request than the context's, or a piece out of
  // order (docs/keys-and-identity.md); also an OPEN_PAIR or ROOT_CHANGE whose KEY parts are not both pending is
  // KEY_INCOMPLETE as OPEN's are. A piece that does not verify is BAD_SIGNATURE. No position; the context is unchanged.
  BACKUP_REFUSED = 20,
  // An OPEN or OPEN_PAIR of a keyless slot that no opening deposit funded for its key (open_funded below;
  // 8 December 2026: a small deposit is required to open an account slot). No position; nothing changes.
  UNFUNDED = 21
#if TC_WORM_VM
  // Worm VM v2 (worm/worm_vm_auth.cuh): a v2 request or leader row the v2 rules refused (its class and code in
  // result.control: class << 8 | code, coreb/API.md). No position, no nonce used, nothing changed. 22: 21 is UNFUNDED.
  , WORM_REFUSED = 22
#endif
  // An OPEN, OPEN_PAIR or ROOT_CHANGE past its term's cap on the keys it installs (PoolCounts: OPENED_INSTALL_CAP,
  // CHANGED_INSTALL_CAP). No position, no nonce used, nothing changed; it may be sent again in a later term.
  , KEY_POOL_FULL = 23
};
// NO_FREE_SLOT (decided 12 November): a grant with every session slot held
// by an active session is a market rejection: it takes its position, uses its
// root nonce and installs nothing (docs/keys-and-identity.md).
// AWAITING_BACKUP (docs/keys-and-identity.md): a root-signed request of an account whose root has an
// SLH-DSA half passed its Falcon check and opened the account's backup context: it takes its position, uses no root
// nonce and changes nothing else; an SLH_PART that verified and is not the last takes its position with it too. The
// last piece's result is the root request's own.
enum ControlResult : uint32_t { CONTROL_OK, SESSION_NOT_FOUND, NO_FREE_SLOT, GRANT_BEFORE_REVOKE, AWAITING_BACKUP };
// An account's root nonces (grants, revocations): consecutive. `revoked`: the
// revocation watermark (decided 12 November): one more than the root nonce
// of the account's latest revocation, 0 for none. A grant whose root nonce is
// below it is a market rejection (GRANT_BEFORE_REVOKE). With consecutive root
// nonces it cannot fire; it keeps a grant signed before a revocation from ever
// taking effect after it should root ordering be loosened. Why a revoked
// session is dead for good without a list of dead keys:
// docs/keys-and-identity.md. Committed (seal). 32 bytes.
// `keyed`: the account has a root key at genesis (set by init; root_keyed below). NOT committed (it is a
// function of the genesis), and kept so that a keyless slot (an account that opens on the chain) is told apart.
// `opened`: the key an OPEN installed in this slot this term, named by its tag (opened_tag: the key hash's first 8
// bytes, low bit set), 0 for none. NOT committed itself (the state's opened_root binds the key's whole hash); it
// travels with the cursor, so a state banked, copied or discarded keeps or loses its slot's key with it, and the
// key's bytes (opened_keys, outside the state) are used only for a slot whose cursor names them (root_key).
struct Cursor { uint64_t next; uint32_t exhausted, keyed; uint64_t revoked, opened; };
static_assert(sizeof(Cursor) == 32, "a root cursor grows by 16 bytes");
// A session's replay state (docs/keys-and-identity.md, decided
// on 12 November): the highest nonce used and which of the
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
#if TC_CB_LAZY_KEY_TABLES
// Two-tier lazy Ed25519 session key store (outside State, shared per GPU):
// - Tier 1: decompressed -A point (ge_p3, 160 B) for every session slot 0..S-1,
//   installed in ~12 us on GRANT with no KeyTable precomputation.
// - Tier 2: configurable hot KeyTable<2> pool (30,752 bytes per slot),
//   lazily promoted once a session reaches LAZY_PROMOTE_AT trades.
constexpr unsigned SESSION_TABLE = 2;
using SessionTable = crypto::ed25519::fast::KeyTable<SESSION_TABLE>;
static_assert(sizeof(SessionTable) % 16 == 0, "a session grows by a multiple of 16");
struct Session {
  uint32_t account, active;
  uint64_t id, granted_at;
  uint8_t key[32];       // the Ed25519 key, or for a Falcon session sha256 of its 897-byte key (falcon_key_read)
  NonceWindow nonce;
  // Byte 0: the session's scheme mark (session_mark below: 0 Ed25519, SCHEME_FALCON a Falcon-512 session); byte 1:
  // the way of falcon_keys its key is in (session_way: 0 or 1, 0 for Ed25519); the other bytes zero. Both committed
  // through session_active_word, only when not 0 (docs/keys-and-identity.md).
  uint64_t pad_align;
};
static_assert(sizeof(Session) == 80 && sizeof(Session) % 16 == 0, "compact 80-byte consensus session");

#ifndef TC_LAZY_SESSION_CAP
#ifdef TC_TRAFFIC_SESSIONS
#define TC_LAZY_SESSION_CAP TC_TRAFFIC_SESSIONS
#else
#define TC_LAZY_SESSION_CAP 131072
#endif
#endif
constexpr uint32_t LAZY_SLOTS = TC_LAZY_SESSION_CAP;
#ifndef TC_LAZY_HOT_CAP
#define TC_LAZY_HOT_CAP 1024
#endif
constexpr uint32_t LAZY_HOT_CAP = TC_LAZY_HOT_CAP;
static_assert(LAZY_HOT_CAP >= 64 && !(LAZY_HOT_CAP & (LAZY_HOT_CAP - 1)));
constexpr uint32_t LAZY_PROMOTE_AT = 16;
static_assert((LAZY_SLOTS & (LAZY_SLOTS - 1)) == 0 && LAZY_SLOTS >= 8, "lazy_points power-of-two capacity");
constexpr uint32_t LAZY_WAYS = 4;
constexpr uint32_t LAZY_BUCKETS = LAZY_SLOTS / LAZY_WAYS;
struct alignas(16) LazyPoint {
  uint8_t key[32];
  crypto::ed25519::ref10::ge_p3 neg_point;
  uint32_t ready, hot_slot, uses, pad;
};
__device__ LazyPoint lazy_points[LAZY_SLOTS];
__device__ SessionTable lazy_hot[LAZY_HOT_CAP];
__device__ uint32_t lazy_hot_next;

// Key-addressed 4-way set-associative hash (with secondary bucket = 8 ways total)
// keyed by the 32-byte Ed25519 pubkey so multiple markets share one fixed pool
// with zero cross-market slot collisions and automatic cross-market key reuse.
TC_FN uint32_t lazy_bucket(const uint8_t key[32]) {
  uint64_t h = read64(key) ^ (read64(key + 8) * 0x9e3779b97f4a7c15ull) ^
               (read64(key + 16) * 0xbf58476d1ce4e5b9ull) ^ (read64(key + 24) * 0x94d049bb133111ebull);
  h ^= h >> 33;
  return uint32_t(h) & (LAZY_BUCKETS - 1);
}

TC_FN LazyPoint* lazy_find_cell(const uint8_t key[32]) {
  const uint32_t b0 = lazy_bucket(key);
  for (uint32_t probe = 0; probe < 2; ++probe) {
    const uint32_t base = ((b0 + probe) & (LAZY_BUCKETS - 1)) * LAZY_WAYS;
    for (uint32_t w = 0; w < LAZY_WAYS; ++w) {
      auto& cell = lazy_points[base + w];
      if (cell.ready == 2 && equal(cell.key, key, 32)) return &cell;
    }
  }
  return nullptr;
}

TC_FN void lazy_install_point(uint32_t slot, const uint8_t key[32], const crypto::ed25519::ref10::ge_p3& pt) {
  (void)slot;
  const uint32_t b0 = lazy_bucket(key);
  for (uint32_t probe = 0; probe < 2; ++probe) {
    const uint32_t base = ((b0 + probe) & (LAZY_BUCKETS - 1)) * LAZY_WAYS;
    for (uint32_t w = 0; w < LAZY_WAYS; ++w) {
      auto& cell = lazy_points[base + w];
      if (cell.ready == 2 && equal(cell.key, key, 32)) return;
    }
  }
  for (uint32_t probe = 0; probe < 2; ++probe) {
    const uint32_t base = ((b0 + probe) & (LAZY_BUCKETS - 1)) * LAZY_WAYS;
    for (uint32_t w = 0; w < LAZY_WAYS; ++w) {
      auto& cell = lazy_points[base + w];
      if (atomicCAS(&cell.ready, 0u, 1u) == 0u) {
        cell.hot_slot = LAZY_HOT_CAP;
        cell.uses = 0;
        for (uint32_t i = 0; i < 32; ++i) cell.key[i] = key[i];
        cell.neg_point = pt;
        __threadfence();
        atomicExch(&cell.ready, 2u);
        return;
      }
    }
  }
}

TC_FN const SessionTable* lazy_table_if_hot(uint32_t slot, const uint8_t key[32]) {
  (void)slot;
  const auto* cell = lazy_find_cell(key);
  if (!cell) return nullptr;
  const uint32_t hot = cell->hot_slot;
  if (hot < LAZY_HOT_CAP && crypto::ed25519::fast::matches(key, 32, lazy_hot[hot]))
    return &lazy_hot[hot];
  return nullptr;
}

TC_FN const crypto::ed25519::ref10::ge_p3* lazy_point_if_ready(uint32_t slot, const uint8_t key[32]) {
  (void)slot;
  const auto* cell = lazy_find_cell(key);
  return cell ? &cell->neg_point : nullptr;
}

static __device__ __noinline__ void lazy_maybe_promote(uint32_t slot, const uint8_t key[32],
                                                       crypto::ed25519::ref10::fe* z,
                                                       crypto::ed25519::fast::PrepareWork& work) {
  (void)slot;
  auto* cell = lazy_find_cell(key);
  if (!cell || cell->hot_slot != LAZY_HOT_CAP) return;
  if (atomicAdd(&cell->uses, 1u) + 1u != LAZY_PROMOTE_AT) return;
  const uint32_t claimed = atomicAdd(&lazy_hot_next, 1u);
  if (claimed >= LAZY_HOT_CAP) return;
  work.row = cell->neg_point;
  if (crypto::ed25519::fast::prepare_point<SESSION_TABLE>(key, lazy_hot[claimed], z, work)) {
    __threadfence();
    cell->hot_slot = claimed;
  }
}

__device__ uint32_t lazy_promoted_through;

struct alignas(16) LazyWarpScratch {
  static constexpr uint32_t LADDER_STEPS = 4 * SESSION_TABLE * (SessionTable::ROWS - 1) + 1;
  crypto::ed25519::fast::LadderRow ladder[LADDER_STEPS];
  crypto::ed25519::ref10::ge_p3 bases[SessionTable::ROWS];
};

template<typename State, typename Scratch, typename Group>
static __device__ __noinline__ void lazy_promote_new_sessions(
    const State& state, Scratch* scratch, uint32_t scratch_cap, Group g,
    uint32_t* promoted_through_ptr = nullptr) {
  static_assert(SESSION_TABLE == 2 && SessionTable::ROWS == 32,
                "warp-parallel lazy promotion expects 32 rows (KeyTable<2>)");
  uint32_t& cursor = promoted_through_ptr ? *promoted_through_ptr : lazy_promoted_through;
  const uint32_t count = state.session_count;
  const uint32_t start = count < cursor ? 0u : cursor;
  if (start < count) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = g.rank() >> 5;
    const uint32_t warps = g.size() >> 5;
    const uint32_t max_warps = uint32_t((size_t(scratch_cap) * sizeof(Scratch)) / sizeof(LazyWarpScratch));
    // A burst may be larger than the hot pool. Finish all writes in one
    // revolution before a later warp can claim the same table again.
    for (uint32_t base = start; base < count;) {
      const uint32_t end = base + min(count - base, LAZY_HOT_CAP);
      if (!(blockDim.x & 31u) && warps && warp < max_warps) {
        auto& ws = reinterpret_cast<LazyWarpScratch*>(scratch)[warp];
        for (uint32_t i = base + warp; i < end; i += min(warps, max_warps)) {
          auto* cell = lazy_find_cell(state.sessions[i].key);
          uint32_t claimed = LAZY_HOT_CAP;
          if (!lane && cell && cell->ready == 2) {
            const uint32_t cur = cell->hot_slot;
            const bool already_hot = cur < LAZY_HOT_CAP &&
                crypto::ed25519::fast::matches(cell->key, 32, lazy_hot[cur]);
            if (!already_hot) {
              // Clock-hand wrap eviction between ranges (never concurrent with verify_prepared).
              claimed = atomicAdd(&lazy_hot_next, 1u) % LAZY_HOT_CAP;
            }
          }
          claimed = __shfl_sync(0xffffffffu, claimed, 0);
          if (claimed >= LAZY_HOT_CAP || !cell) continue;
          // All 32 lanes of the warp build this KeyTable<2> in parallel:
          // 32-lane column Montgomery ladder -> 32-lane Edwards X-sign recovery ->
          // 32-lane parallel prepare_row (1 lane per row 0..31).
          crypto::ed25519::fast::key_ladder_columns<SESSION_TABLE>(cell->neg_point, ws.ladder);
          __syncwarp();
          crypto::ed25519::fast::recover_key_bases<SESSION_TABLE>(cell->neg_point, ws.ladder, ws.bases);
          __syncwarp();
          auto& tbl = lazy_hot[claimed];
          crypto::ed25519::fast::prepare_row(tbl.rows[lane], ws.bases[lane]);
          tbl.key[lane] = cell->key[lane];
          __threadfence();
          __syncwarp();
          if (!lane) cell->hot_slot = claimed;
        }
      }
      g.sync();
      base = end;
    }
  }
  if (!g.rank()) cursor = count;
  g.sync();
}
#else
// A session key's prepared table (crypto/ed25519_fast.cuh) at the smallest
// layout, T = 16: 3,872 bytes a session. Decided on 11 November
//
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
  uint8_t key[32];       // the Ed25519 key, or for a Falcon session sha256 of its 897-byte key (falcon_key_read)
  NonceWindow nonce;
  // Byte 0: the session's scheme mark, byte 1: its key's way (session_mark, session_way below), as in the lazy-table
  // build's record (docs/keys-and-identity.md). Added 6 December: the table below moved 8 bytes (this build is
  // not the production one).
  uint64_t pad_align;
  // Built from `key` when the grant is admitted (apply_with), and from then on
  // what the session's orders are checked with (verify_prepared: the same
  // decision as verify_valid_key for the key it was built from, and a table
  // built from another key is refused). Derived from `key`: NOT committed
  // (seal hashes the fields above) and not consensus state. Last, so every
  // other offset is as it was.
  SessionTable table;
};
#endif
// The scheme a session signs with (docs/keys-and-identity.md), its record's mark: 0 for Ed25519 (every
// session GRANT or GRANT_KEYED 0x01 installs, and every session before 6 December), SCHEME_FALCON for Falcon-512. A
// Falcon session's `key` is the hash of its key; its requests are checked only by apply_with's Falcon branch, never
// by Ed25519 code: every Ed25519 fast path and verdict cache asks session_ed25519 first and leaves any other session
// to ordered admission. A revoked session keeps its mark.
TC_FN uint32_t session_mark(const Session& v) { return uint32_t(v.pad_align & 0xff); }
TC_FN bool session_ed25519(const Session& v) { return session_mark(v) == 0; }
TC_FN bool session_falcon(const Session& v) { return session_mark(v) == SCHEME_FALCON; }
// A Falcon session's way in falcon_keys (0 or 1; 0 for an Ed25519 session).
TC_FN uint32_t session_way(const Session& v) { return uint32_t((v.pad_align >> 8) & 0xff); }
// The u32 the authority hashes for a session in place of `active`: active | mark << 8 | way << 16. Scheme and way are
// folded in only when they are not 0, so every all-Ed25519 state root stays byte for byte what it was; the carried
// words' first (account | this << 32, core_b_live_sink.cu) puts the mark in bits 40..47 and the way in 48..55.
TC_FN uint32_t session_active_word(const Session& v) {
  return v.active | (session_mark(v) << 8) | (session_way(v) << 16);
}

#if TC_AUTH_MERKLE_AUTHORITY
constexpr uint32_t AUTH_GROUP = 16;
constexpr uint32_t auth_leaf_count(uint32_t n) {
  uint32_t g = 2;
  const uint32_t need = (n + AUTH_GROUP - 1) / AUTH_GROUP;
  while (g < need) g <<= 1;
  return g;
}
template<uint32_t Roots, uint32_t Sessions> struct AuthKept {
  static constexpr uint32_t ROOT_LEAVES = auth_leaf_count(Roots);
  static constexpr uint32_t SESSION_LEAVES = auth_leaf_count(Sessions);
  merkle::Tree<ROOT_LEAVES> roots;
  merkle::Tree<SESSION_LEAVES> sessions;
};
#endif
struct Result {
  uint64_t position;
  uint32_t kind, control;
  Outcome trade;
  uint8_t history[32];
};
struct Receipt {
#if TC_MARKET_TRANSFER
  uint32_t account, root:8, cash_op:8, cash_version:16;
#else
  uint32_t account, root:24, cash_op:8;
#endif
  uint64_t session, nonce;
  uint8_t request[32];
  Result result;
};
#if TC_MARKET_TRANSFER
// Ordinary receipt copies keep their existing stride. A cash receipt selects an immutable
// cell at its position. A scalar writer can always find one cell outside every live bank.
struct CashRecord {
  uint64_t position, dest, seq, after_lo, after_hi, open_tag;
  uint8_t executed_id[32], cash_id[32];
};
static_assert(sizeof(Receipt)==168 && xfer::BANKS<65535);
__device__ CashRecord cash_records[xfer::BANKS+1][TC_HISTORY];
__device__ Receipt* receipt_banks[xfer::BANKS];

TC_FN CashRecord& save_cash(Receipt& saved,uint64_t position,const uint8_t* id,const uint8_t* original) {
  const unsigned index=(position-1)%TC_HISTORY;
  unsigned version=0;
  for (;version<xfer::BANKS+1;++version) {
    bool used=false;
    for (unsigned b=0;b<xfer::BANKS && !used;++b)
      used=receipt_banks[b] && receipt_banks[b][index].cash_version==version+1;
    if (!used) break;
  }
  auto& row=cash_records[version][index];
  row.position=position;
  __builtin_memcpy(row.executed_id,id,32);
  __builtin_memcpy(row.cash_id,original,32);
  saved.cash_version=version+1;
  return row;
}
TC_FN const CashRecord* cash_record(const Receipt& r) {
  if (!r.cash_version || r.cash_version>xfer::BANKS+1 || !r.result.position) return nullptr;
  const auto& row=cash_records[r.cash_version-1][(r.result.position-1)%TC_HISTORY];
  return row.position==r.result.position && xfer::same(row.executed_id,r.request,32) ? &row : nullptr;
}
#endif
// A root-signed receipt's `session` word (roots 1 and 2): a CASH request's op (tc.cuh OP_WITHDRAW, OP_ORACLE_IN, ...),
// else 0. A root receipt has no session; retries match root receipts without this word, and no leaf, root or export
// reads it (receipts are not committed). The bridge sink tells a withdraw from oracle cash by it: their outcomes are
// alike (core_b_bridge_sink.cuh is_applied_withdraw; security review finding 3). Without TC_COLLATERAL
// there is no CASH request (auth_wire.cuh), so the word is always 0 (vram_stage2_layout.cu compiles this file so).
#if TC_SPOT || TC_UNIFIED
// The spot market (and the unified engine, contract 14.8): a CASH request's op and, in bits 8.., its asset (its side: 0 the quote, 1 the base), so the bridge
// sink's release and withdraw facts count each asset's withdrawals against its own outbound total.
TC_FN uint64_t root_receipt_word(uint32_t kind, uint8_t op, uint8_t side) {
  return kind == CASH ? uint64_t(op) | uint64_t(side & 1u) << 8 : 0;
}
#elif TC_COLLATERAL
TC_FN uint64_t root_receipt_word(uint32_t kind, uint8_t op) { return kind == CASH ? op : 0; }
#else
TC_FN uint64_t root_receipt_word(uint32_t, uint8_t) { return 0; }
#endif
template<uint32_t Roots> struct Genesis {
  uint8_t id[32];
  uint8_t keys[Roots][crypto::falcon::PUBLIC_BYTES];
  // Each root's SLH-DSA-SHA2-128s half (docs/keys-and-identity.md): all zero for a Falcon-only root. From
  // the configuration's SLH section, present only when a half is not zero (runtime/genesis.cuh; committee.cuh configure
  // hashes them into the configuration's identity only then).
  uint8_t slh[Roots][SLH_KEY_BYTES];
  // The schemes this market's genesis starts with deprecated (docs/keys-and-identity.md): bit (1 << id)
  // per scheme id (SCHEME_ED25519, SCHEME_FALCON); 0 for none. From the description's deprecation section (runtime/
  // genesis.cuh), hashed into the configuration's identity only when a market's set is not empty (committee.cuh).
  uint32_t deprecated, deprecated_pad;
#if TC_SPOT
  // The spot market at genesis (docs/markets.md): each root's base and
  // quote (little-endian u64), the grid's lo, step and LOT (little-endian u64; the opening checks spot_grid_valid) and
  // the faucet flag. Bound by the genesis state's root (the rows, the totals and the grid are in its market header),
  // not by the genesis id. 16 bytes a root and 32 after them: the struct still grows by a multiple of 16.
  uint8_t base[Roots][8], quote[Roots][8];
  uint8_t grid_lo[8], grid_step[8], grid_lot[8];
  uint8_t test_faucet;
  uint8_t spot_pad[7];
#elif TC_UNIFIED
  // The unified engine at genesis: the faucet flag only; the rows, the directory and the sections are the opening
  // economics' (contract 14.2: tc_live_sink_init writes them after auth::init), bound by the state root.
  uint8_t test_faucet;
  uint8_t unified_pad[15];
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
