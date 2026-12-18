// Part of auth.cuh, included only from there (inside namespace tc::auth).
// Pending keys (KEY parts), backup contexts, the State itself, scheme deprecation, and the keys outside the
// state: the keys OPEN installed, the ROOT_CHANGE pairs, and an account's root key.

// A Falcon key on its way into an account slot (docs/keys-and-identity.md): the KEY parts
// that arrived for one key hash. Kept with the state (copied, banked and discarded with it, so a part only an
// abandoned speculation saw is gone with it), NOT committed in the state root, and not carried into the next
// term (an unfinished OPEN sends its parts again). A fixed table of TC_PENDING_KEYS entries in buckets of
// TC_PENDING_WAYS by the slot a part names (its header's account; since 30 November, the coordinator's review
// M1): an entry is a key hash AND that slot, an OPEN joins only the parts sent for its own slot, and a part for a
// new (hash, slot) takes a free entry of the slot's bucket, else the one whose first part came longest ago (`at`,
// its position). So a flood of free KEY parts can push out a waiting pair only by naming slots of its bucket (a
// targeted slot, as taking the slot first would be: a cost or deposit gate on opening is a policy decision);
// before, 256 parts with random hashes flushed every pair on the chain.
#ifndef TC_PENDING_KEYS
#define TC_PENDING_KEYS 4096
#endif
#ifndef TC_PENDING_WAYS
#define TC_PENDING_WAYS 4
#endif
constexpr uint32_t PENDING_KEYS = TC_PENDING_KEYS, PENDING_WAYS = TC_PENDING_WAYS;
constexpr uint32_t PENDING_BUCKETS = PENDING_KEYS / PENDING_WAYS;
static_assert(PENDING_WAYS && PENDING_KEYS % PENDING_WAYS == 0, "whole buckets of pending keys");
struct PendingKey {
  uint64_t at;                       // the position of the entry's first part; 0: free
  uint8_t hash[32];                  // sha256 of the key
  uint8_t part[2][KEY_PART_BYTES];   // key bytes 0..448, 449..896 (part 1's last byte the zero pad)
  uint8_t have;                      // bit i: part i arrived
  uint8_t pad;
  uint32_t slot;                     // the account slot the parts name (KEY header), the OPEN's slot
};
static_assert(sizeof(PendingKey) == 944 && sizeof(PendingKey) % 16 == 0, "a pending key grows by 16s");
// Backup contexts (docs/keys-and-identity.md): a root-signed request of
// an account whose root has an SLH-DSA half, its Falcon signature checked, waiting for its SLH_PART pieces. One a account
// (a request at the account's next root nonce; a different one replaces it). In buckets of BACKUP_WAYS by account; a new
// one takes a free entry of its bucket, else the one opened longest ago (only a Falcon-valid request opens one, until
// Falcon is deprecated). Kept with the state (copied, banked and discarded with it, as the KEY parts are) and committed
// (docs/keys-and-identity.md): a fixed tree over the table's entries
// (backup_nodes), whose root seal folds into the authority while a context is open (backup_count > 0); every change of
// an entry rehashes its leaf and the path above it. Not carried into the next term: every validator opens a term from
// the same agreed state with none open, and an unfinished root request is sent again.
#ifndef TC_BACKUP_CONTEXTS
#define TC_BACKUP_CONTEXTS 1024
#endif
#ifndef TC_BACKUP_WAYS
#define TC_BACKUP_WAYS 4
#endif
constexpr uint32_t BACKUP_CONTEXTS = TC_BACKUP_CONTEXTS, BACKUP_WAYS = TC_BACKUP_WAYS;
constexpr uint32_t BACKUP_BUCKETS = BACKUP_CONTEXTS / BACKUP_WAYS;
static_assert(BACKUP_WAYS && BACKUP_CONTEXTS % BACKUP_WAYS == 0, "whole buckets of backup contexts");
static_assert(BACKUP_CONTEXTS >= 2 && (BACKUP_CONTEXTS & (BACKUP_CONTEXTS - 1)) == 0, "the contexts' tree is whole");
constexpr uint32_t BACKUP_SIGNED_BYTES = HEADER_BYTES + 64;   // a root request's header and body (at most 64 bytes)
struct BackupContext {
  uint64_t at;                                // the position it opened at; 0: free
  uint64_t nonce;                             // its request's root nonce
  uint32_t account, length;                   // the account; the request's signed bytes
  uint32_t pieces, pad;                       // the pieces verified so far
  uint8_t id[32];                             // the request's id: the backup signature's message
  uint8_t r_commit[R_COMMIT_BYTES];           // its R commitment (header bytes 76..79, 100..103: auth_wire.cuh)
  uint8_t bytes[BACKUP_SIGNED_BYTES];         // the request's header and body
  crypto::slh_dsa::PieceState piece;          // the piecewise check, as far as it went
  Result opened;                              // its AWAITING_BACKUP result (an exact retry's answer): not committed
};
static_assert(sizeof(BackupContext) % 8 == 0, "a backup context is copied in 8-byte words");
// A context's committed bytes: everything before `opened`, laid out with no implicit padding (every byte is set by
// `c = {}` and the fields), as checkpoint_export.BACKUP_COMMITTED reads them from a snapshot.
constexpr uint32_t BACKUP_COMMITTED = 72 + BACKUP_SIGNED_BYTES + sizeof(crypto::slh_dsa::PieceState);
static_assert(offsetof(BackupContext, id) == 32 && offsetof(BackupContext, r_commit) == 64 &&
              offsetof(BackupContext, bytes) == 72 && offsetof(BackupContext, piece) == 72 + BACKUP_SIGNED_BYTES &&
              offsetof(BackupContext, opened) == BACKUP_COMMITTED && BACKUP_COMMITTED == 544,
              "a backup context's committed bytes (checkpoint_export.BACKUP_COMMITTED)");
// The keys a term installed into this validator's key pools (falcon_keys, opened_keys and changed_keys: their
// admission caps below and in falcon_scratch.cuh), counted as the consensus rules install them: each Falcon session key
// the term's opening carried in or a grant that applies wrote, each OPEN that applies, each ROOT_CHANGE that applies.
// Every validator's counts are equal (a discarded speculation's go with its state), and a pool's cap is checked against
// them, never against how full the pool is (pool_alloc: a discarded speculation's entries stay there). NOT committed;
// copied with the authority (copy_pending); zero at init, the opening sets falcon.
struct PoolCounts { uint32_t falcon, opened, changed, pad; };
static_assert(sizeof(PoolCounts) == 16, "the pool counts keep the state a multiple of 8 bytes");
// Template sizes allocate prototype storage; they are not trading limits.
// Commitment format 2 (docs/state-commitments.md). Consensus state is the
// market, the nonce cursors, the sessions and the transcript. A market does not
// stop when a table here fills: results are committed once, as transcript
// leaves, and are not part of the state.
template<uint32_t Roots, uint32_t Sessions, uint32_t Receipts> struct State {
#if TC_UNIFIED
  // The unified engine (the unified contract; tc/unified.cuh): every account's row, the
  // sections (one a market: book, positions, terms or grid, record, credit line, oracle counters), the directory and the
  // derived caches. It keeps the member's name: `market.executed` is the engine's count, the chain's position (contract
  // 14.1), which is what every core B path reads it for; anything else of a single market does not exist here, so a
  // path not yet ported fails to compile.
  uni::Engine market;
#else
  MarketState market;
#endif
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
#if TC_UNIFIED
  uni::Kept kept;   // the engine's kept trees (commitment/unified.cuh), on the same terms
  // Beside the engine, not committed: the marks of the events since the kept trees were last named (one Touched for a
  // run of events, marked into the trees once at the next root: unified_marks_* in auth/record.cuh; the trees are named
  // by the engine's version tag, market.digest, and its count). `chain`: the chain's market id (MARKET: the node
  // events root's and the network field's; contract 14.1), from init.
  uint64_t marks_since;
  uint32_t marks_open, chain;
  uni::Touched marks;
#else
  merkle::Kept kept;
#endif
#if TC_AUTH_MERKLE_AUTHORITY
  AuthKept<Roots, Sessions> auth_kept;
#endif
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
  // KEY parts on their way to an OPEN (PendingKey). Last, so every other offset is as it was.
  PendingKey pending[PENDING_KEYS];
  // The keys OPEN installed this term (docs/keys-and-identity.md), in the order they applied:
  // zero before the first, then opened_step(root, account, sha256(key)) at each. Committed: seal folds it into the
  // authority when it is not zero (a term with no OPEN keeps its roots as before). Copied with the pending keys.
  uint8_t opened_root[32];
  // The open backup contexts (BackupContext): copied with the pending keys, right after the opened root, with their
  // tree (node 1 the root, node BACKUP_CONTEXTS + i entry i's leaf; a node over free entries only is zero) and count.
  BackupContext backup[BACKUP_CONTEXTS];
  uint8_t backup_nodes[2 * BACKUP_CONTEXTS][32];
  uint32_t backup_count;
  // The schemes deprecated in this market (docs/keys-and-identity.md): bit (1 << scheme id); from its
  // genesis (init) and, once built, the ordered SCHEME_DEPRECATE event (scheme_deprecate). One-way. Committed: seal
  // folds it into the authority when it is not zero.
  uint32_t deprecated;
#if TC_WORM_GUARD
  // The worm table (worm.cuh): committed, through its running digest (seal).
  worm::Table worm;
#endif
#if TC_WORM_VM && !TC_UNIFIED_WORM_VM
  // (A unified chain's bank is its engine's, State::market.worm: worm/worm_vm_unified.cuh.)
  // Worm VM v2's bank (coreb::Bank: staged parts, owners' worm-stake funds, allocated sub-accounts, the registry with
  // its states and ownership index, the mark, the tape). Committed through the
  // manifest head each v2 event's leaf binds and, while a worm is active, the subroot seal folds into the authority.
  // Copied with the state (copy_state and copy_live_bank copy it word for word).
  tc_worm::coreb::Bank worm_vm;
  // The market's v2 parameters (the opening's: worm/worm_vm_auth.cuh, the sink's tc_live_sink_worm_vm_open):
  // max_tick_compute_units and initial_margin_bps.
  // worm_vm_mark_n: the oracle position of the bank's mark (only a newer import replaces it; settle/chain_auth.cuh).
  // worm_vm_open: 1 once the market's v2 opening is in the bank (tc_live_sink_worm_vm_open, or a carried opening's
  // section: open_carried), 0 before; only then does the state export carry the bank and the opening digest bind it.
  uint64_t worm_vm_units, worm_vm_mark_n;
  uint32_t worm_vm_margin_bps, worm_vm_open;
#endif
  // The keys this term installed into the key pools (PoolCounts). Last, so every other offset is as it was.
  PoolCounts pools;
};
// The pending keys copied by every thread of a group, in 8-byte words (the places that copy a state's authority
// field by field copy these too); the caller supplies the barrier after it.
// The opened root, the backup contexts with their tree and count, and the deprecated schemes lie right after them and
// are copied with them; so are the pool counts (PoolCounts), at the state's end.
template<uint32_t R, uint32_t S, uint32_t H, typename Group>
TC_FN void copy_pending(const State<R,S,H>& from, State<R,S,H>& to, Group group) {
  using St = State<R,S,H>;
  constexpr uint64_t bytes = offsetof(St, deprecated) + sizeof(from.deprecated) - offsetof(St, pending);
  static_assert(offsetof(St, opened_root) == offsetof(St, pending) + sizeof(from.pending) &&
                offsetof(St, backup) == offsetof(St, opened_root) + sizeof(from.opened_root) &&
                offsetof(St, backup_nodes) == offsetof(St, backup) + sizeof(from.backup) &&
                offsetof(St, backup_count) == offsetof(St, backup_nodes) + sizeof(from.backup_nodes) &&
                offsetof(St, deprecated) == offsetof(St, backup_count) + 4 && bytes % 8 == 0,
                "copied in 8-byte words");
  const uint64_t* f = reinterpret_cast<const uint64_t*>(from.pending);
  uint64_t* t = reinterpret_cast<uint64_t*>(to.pending);
  for (uint64_t i = group.rank(); i < bytes / 8; i += group.size()) t[i] = f[i];
  if (!group.rank()) to.pools = from.pools;
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void copy_pending(const State<R,S,H>& from, State<R,S,H>& to) {
  for (uint32_t i = 0; i < PENDING_KEYS; ++i) to.pending[i] = from.pending[i];
  for (uint32_t i = 0; i < 32; ++i) to.opened_root[i] = from.opened_root[i];
  for (uint32_t i = 0; i < BACKUP_CONTEXTS; ++i) to.backup[i] = from.backup[i];
  for (uint32_t i = 0; i < 2 * BACKUP_CONTEXTS; ++i) for (uint32_t j = 0; j < 32; ++j) to.backup_nodes[i][j] = from.backup_nodes[i][j];
  to.backup_count = from.backup_count; to.deprecated = from.deprecated;
  to.pools = from.pools;
}
// ---- Scheme deprecation (docs/keys-and-identity.md) ---------
// A market's deprecated schemes: bit (1 << id) of State.deprecated. Effects (apply_key, apply_with):
// - a deprecated session scheme (SCHEME_ED25519, SCHEME_FALCON): grants naming it and requests of its sessions are
//   SCHEME_REFUSED (no position, no nonce used);
// - Falcon deprecated: a paired root's request is not Falcon-checked (its SLH-DSA pieces alone decide it), so anyone can
//   open or replace its backup context (a delay, never a forgery); a Falcon-only root's requests, OPEN, OPEN_PAIR and a
//   ROOT_CHANGE to a Falcon-only pair are SCHEME_REFUSED: nothing of a Falcon-only account moves (its funds stay put).
constexpr uint32_t DEPRECABLE = DEPRECATED_SCHEMES;   // auth_wire.cuh
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool scheme_deprecated(const State<R,S,H>& s, uint8_t scheme) {
  return scheme < 32 && (s.deprecated >> scheme & 1u) != 0;
}
// ENTRY POINT, NOT BUILT: the ordered SCHEME_DEPRECATE(scheme) event (spec sections 6 and 7) is to call this at its
// position, once its certificate (more than two thirds of the weight under the validators' SLH-DSA identity keys, a
// committee field that does not exist yet) has been checked. No request kind, import or genesis path calls it today; a
// genesis sets State.deprecated in init. One-way: it only sets bits. False (nothing changed) for a scheme that cannot
// be deprecated (SLH-DSA, unknown ids).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool scheme_deprecate(State<R,S,H>& s, uint8_t scheme) {
  if (scheme >= 32 || !(DEPRECABLE >> scheme & 1u)) return false;
  s.deprecated |= 1u << scheme;
  return true;
}
// The bytes of the keys OPEN installed, by account slot: this validator's, outside the state and outside consensus
// (a state names its slot's key by Cursor.opened; the opened root commits to it). An entry is written only when an
// OPEN applies (apply_key), never by a refused one, and read only through root_key, for a slot whose cursor names
// the entry's tag; a slot a discarded speculation opened is keyless again in the state it returns to, so whatever
// that speculation wrote here is never read (a later OPEN of the slot writes its own key). One market chain per
// module, as the service runs them (one sink a market).
// `opened_at`: the stream position of the OPEN that installed the entry (56 bits, little-endian; in what was the
// struct's padding, so nothing grows). The order of the term's OPENs is what the state's opened root chains them in
// (opened_step), and no state keeps it: a background checkpoint's host check sorts the opened slots by it and rebuilds
// the opened root (checkpoint_export.opened_order; docs/runtime.md,
// "Background checkpoints"). Not consensus state and read by nothing on the card.
// `slh`: the SLH-DSA half an OPEN_PAIR installed with it (all zero for an OPEN's Falcon-only root).
struct OpenedKey {
  uint64_t tag;                                   // opened_tag of the key's hash; 0: none
  uint8_t key[crypto::falcon::PUBLIC_BYTES];
  uint8_t opened_at[7];
  uint8_t slh[SLH_KEY_BYTES];
  uint32_t account;
};
static_assert(offsetof(OpenedKey, account) + 8 == sizeof(OpenedKey), "checkpoint opened owner offset");
// Index zero is empty. Only the first writer for a logical entry reserves a
// physical slot. Publish its owner before making the index visible to readers.
constexpr uint32_t KEY_ALLOCATING = UINT32_MAX;
template<class Key, size_t N>
TC_FN Key* pool_ptr(Key (&pool)[N], const uint32_t& index) {
  const uint32_t n = *reinterpret_cast<const volatile uint32_t*>(&index);
  return n && n <= N ? &pool[n - 1] : nullptr;
}
template<class Key, size_t N>
TC_FN Key* pool_alloc(Key (&pool)[N], uint32_t& index, uint32_t& count, uint32_t owner) {
  uint32_t n = atomicCAS(&index, 0u, KEY_ALLOCATING);
  if (!n) {
    // Saturating reservation: repeated requests at capacity cannot wrap the counter.
    n = atomicAdd(&count, 0u);
    while (n < N) {
      const uint32_t seen = atomicCAS(&count, n, n + 1);
      if (seen == n) {
        pool[n].account = owner;
        __threadfence();
        atomicExch(&index, n + 1);
        return &pool[n];
      }
      n = seen;
    }
    atomicExch(&index, 0u);
    return nullptr;
  }
  while (n == KEY_ALLOCATING) n = atomicAdd(&index, 0u);
  return n && n <= N ? &pool[n - 1] : nullptr;
}
#ifndef TC_OPENED_KEY_POOL
#define TC_OPENED_KEY_POOL 8192
#endif
// The OPENs a term may apply (PoolCounts.opened): one more is KEY_POOL_FULL (apply_key). Below the pool by the room a
// discarded speculation's entries may take; no cap when the pool holds every account slot.
#ifndef TC_OPENED_INSTALL_CAP
#define TC_OPENED_INSTALL_CAP (TC_OPENED_KEY_POOL / 4 * 3)   // three quarters of the pool: 6,144 of 8,192
#endif
static_assert(TC_OPENED_KEY_POOL > 0);
constexpr uint32_t OPENED_POOL_CAP = TC_OPENED_KEY_POOL < ACCOUNTS ? TC_OPENED_KEY_POOL : ACCOUNTS;
static_assert(OPENED_POOL_CAP == ACCOUNTS || TC_OPENED_INSTALL_CAP < OPENED_POOL_CAP, "the opened keys' cap below the pool");
#ifdef TC_BREAK_KEY_POOL_CAPS
constexpr uint32_t OPENED_INSTALL_CAP = UINT32_MAX;   // Broken build: no cap (service/test_key_pools.py must catch it).
#else
constexpr uint32_t OPENED_INSTALL_CAP = OPENED_POOL_CAP == ACCOUNTS ? UINT32_MAX : TC_OPENED_INSTALL_CAP;
#endif
__device__ OpenedKey opened_keys_pool[OPENED_POOL_CAP];
__device__ uint32_t opened_key_index[ACCOUNTS], opened_key_count;
TC_FN OpenedKey* opened_key_ptr(uint32_t a) {
  return a < ACCOUNTS ? pool_ptr(opened_keys_pool, opened_key_index[a]) : nullptr;
}
TC_FN OpenedKey* opened_key_alloc(uint32_t a) {
  return a < ACCOUNTS ? pool_alloc(opened_keys_pool, opened_key_index[a], opened_key_count, a) : nullptr;
}
TC_FN const OpenedKey* opened_key_const(uint32_t a) { return opened_key_ptr(a); }
// Cursor.opened (docs/keys-and-identity.md): 0, or bit 0 set and bits 3..63 the installed key's hash bits; bit 1
// set: a ROOT_CHANGE's key (changed_keys) rather than an OPEN's (opened_keys), bit 2 the way it is in.
constexpr uint64_t TAG_CHANGED = 2, TAG_WAY = 4;
TC_FN uint64_t opened_tag(const uint8_t hash[32]) { return (read64(hash) & ~uint64_t(7)) | 1; }
TC_FN uint64_t changed_tag(const uint8_t hash[32], uint32_t way) {
  return opened_tag(hash) | TAG_CHANGED | (way ? TAG_WAY : 0);
}
TC_FN bool cursor_changed(const Cursor& c) { return (c.opened & TAG_CHANGED) != 0; }
TC_FN uint32_t cursor_way(const Cursor& c) { return (c.opened & TAG_WAY) ? 1u : 0u; }
// Changed root keys (docs/keys-and-identity.md): the pair a ROOT_CHANGE
// installed, by account slot, two ways a slot, as the Falcon session keys are kept (falcon_keys): outside the state and
// outside consensus (the state's cursor names the key by tag and way; the opened root binds the change record). Written
// only by a ROOT_CHANGE that applies (apply_with, after every refusal, before the first change), into the way the
// executing state's cursor does NOT name (way 0 when the slot's key is not a changed one), so no key the executing state
// or a later one names is overwritten; read only through root_key and root_slh, for a slot whose cursor names the way and
// the tag. The residual risk of falcon_keys applies: an older state (a discard's bank, a re-run's start) can name a key a
// later pair of changes of the slot overwrote; that validator stops (CORRUPT_STATE). `changed_at`: the change's
// position (the record's order in the opened root), `term` the first 8 bytes of the genesis id it was made under and
// `changes` how many changes of the slot that term made with it (1, 2, ...): a background checkpoint's host check
// rebuilds the opened root from them (checkpoint_export.opened_order; docs/keys-and-identity.md); read
// by nothing on the card.
#ifndef TC_ROOT_CHANGE_SLOTS
#ifdef TC_TRAFFIC_ROOTS
#define TC_ROOT_CHANGE_SLOTS TC_TRAFFIC_ROOTS
#else
#define TC_ROOT_CHANGE_SLOTS 64
#endif
#endif
constexpr uint32_t ROOT_CHANGE_SLOTS = TC_ROOT_CHANGE_SLOTS;
struct ChangedKey {
  uint32_t version;                               // even: stable; odd: being written
  uint8_t tag[32];                                // sha256 of key
  uint8_t key[crypto::falcon::PUBLIC_BYTES];
  uint8_t slh[SLH_KEY_BYTES];                     // all zero: a Falcon-only root
  uint8_t changed_at[7];
  uint8_t term[8];                                // the genesis id's first 8 bytes
  uint8_t changes[4];                             // u32 LE: this change's number in its term, for its slot
  uint8_t pad[(16 - (4 + 32 + crypto::falcon::PUBLIC_BYTES + SLH_KEY_BYTES + 7 + 8 + 4) % 16) % 16 - 4];
  uint32_t account;  // logical slot * 2 + way, for compact checkpoint readback
};
static_assert(sizeof(ChangedKey) % 16 == 0 && offsetof(ChangedKey, tag) == 4 && offsetof(ChangedKey, key) == 36 &&
              offsetof(ChangedKey, slh) == 933 && offsetof(ChangedKey, changed_at) == 965 &&
              offsetof(ChangedKey, term) == 972 && offsetof(ChangedKey, changes) == 980 &&
              offsetof(ChangedKey, account) + 4 == sizeof(ChangedKey),
              "a changed key's layout (checkpoint_export.CHANGED_ENTRY)");
#ifndef TC_ROOT_CHANGE_POOL
#define TC_ROOT_CHANGE_POOL 4096
#endif
// The ROOT_CHANGEs a term may apply (PoolCounts.changed): one more is KEY_POOL_FULL (apply_with), as for OPEN.
#ifndef TC_CHANGED_INSTALL_CAP
#define TC_CHANGED_INSTALL_CAP (TC_ROOT_CHANGE_POOL / 4 * 3)   // three quarters of the pool: 3,072 of 4,096
#endif
static_assert(TC_ROOT_CHANGE_POOL > 0);
constexpr uint32_t CHANGED_POOL_CAP = TC_ROOT_CHANGE_POOL < ROOT_CHANGE_SLOTS * 2 ? TC_ROOT_CHANGE_POOL : ROOT_CHANGE_SLOTS * 2;
static_assert(CHANGED_POOL_CAP == ROOT_CHANGE_SLOTS * 2 || TC_CHANGED_INSTALL_CAP < CHANGED_POOL_CAP,
              "the changed keys' cap below the pool");
#ifdef TC_BREAK_KEY_POOL_CAPS
constexpr uint32_t CHANGED_INSTALL_CAP = UINT32_MAX;  // Broken build: no cap.
#else
constexpr uint32_t CHANGED_INSTALL_CAP = CHANGED_POOL_CAP == ROOT_CHANGE_SLOTS * 2 ? UINT32_MAX : TC_CHANGED_INSTALL_CAP;
#endif
__device__ ChangedKey changed_keys_pool[CHANGED_POOL_CAP];
__device__ uint32_t changed_key_index[ROOT_CHANGE_SLOTS][2], changed_key_count;
TC_FN ChangedKey* changed_key_ptr(uint32_t a, uint32_t way) {
  return a < ROOT_CHANGE_SLOTS && way < 2 ? pool_ptr(changed_keys_pool, changed_key_index[a][way]) : nullptr;
}
TC_FN ChangedKey* changed_key_alloc(uint32_t a, uint32_t way) {
  return a < ROOT_CHANGE_SLOTS && way < 2 ? pool_alloc(changed_keys_pool, changed_key_index[a][way], changed_key_count, 2 * a + way) : nullptr;
}
TC_FN uint32_t changed_key_version(const ChangedKey& e) {
  const uint32_t version = *reinterpret_cast<volatile const uint32_t*>(&e.version);
  __threadfence();
  return version;
}
// The changed key slot a's cursor names: null when it names none, or the entry there is not it (or is being written).
TC_FN const ChangedKey* changed_key(const Cursor& c, uint32_t a) {
  if (!cursor_changed(c) || a >= ROOT_CHANGE_SLOTS) return nullptr;
  const auto* entry = changed_key_ptr(a, cursor_way(c));
  if (!entry) return nullptr;
  const ChangedKey& e = *entry;
  const uint32_t version = changed_key_version(e);
  return !(version & 1) && changed_tag(e.tag, cursor_way(c)) == c.opened ? &e : nullptr;
}
// Write a ROOT_CHANGE's pair into slot a's `way` (its key's sha256 the caller checked is `hash`; `position` its position).
// Nothing is written when the way already holds exactly it (the same change run again). False: slot outside the table,
// or another writer holds the entry.
TC_FN bool changed_key_write(uint32_t a, uint32_t way, const uint8_t hash[32], const uint8_t* key, const uint8_t* slh,
                             uint64_t position, const uint8_t term[8], uint32_t changes) {
  if (a >= ROOT_CHANGE_SLOTS || way > 1) return false;
  auto* entry = changed_key_alloc(a, way);
  if (!entry) return false;
  ChangedKey& e = *entry;
  const uint32_t version = changed_key_version(e);
  uint8_t at[7], count[4];
  for (uint32_t i = 0; i < 7; ++i) at[i] = uint8_t(position >> (8 * i));
  for (uint32_t i = 0; i < 4; ++i) count[i] = uint8_t(changes >> (8 * i));
  if (!(version & 1) && equal(e.tag, hash, 32) && equal(e.slh, slh, SLH_KEY_BYTES) && equal(e.changed_at, at, 7) &&
      equal(e.term, term, 8) && equal(e.changes, count, 4))
    return true;
  if ((version & 1) || atomicCAS(&e.version, version, version + 1) != version) return false;
  __threadfence();
  for (uint32_t i = 0; i < 32; ++i) e.tag[i] = hash[i];
  for (uint32_t i = 0; i < crypto::falcon::PUBLIC_BYTES; ++i) e.key[i] = key[i];
  for (uint32_t i = 0; i < SLH_KEY_BYTES; ++i) e.slh[i] = slh[i];
  for (uint32_t i = 0; i < 7; ++i) e.changed_at[i] = at[i];
  for (uint32_t i = 0; i < 8; ++i) e.term[i] = term[i];
  for (uint32_t i = 0; i < 4; ++i) e.changes[i] = count[i];
  __threadfence();
  atomicExch(&e.version, version + 2);
  return true;
}
TC_FN bool any_byte(const uint8_t* b, uint32_t n) {
  uint8_t any = 0;
  for (uint32_t i = 0; i < n; ++i) any |= b[i];
  return any != 0;
}
// Whether account a has a root key: a key at genesis (Cursor.pad, set at init) or one an OPEN installed (its
// root cursor then moved: only an OPEN moves a keyless slot's cursor). Every root-signed request of a keyless
// slot but OPEN is refused (UNKNOWN_ACCOUNT); whatever a keyless slot's genesis key bytes hold is never used.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool root_keyed(const State<R,S,H>& s, uint32_t a) {
  const Cursor& c = s.roots[a];
  return c.keyed || c.next || c.exhausted;
}
// The root key of account a in state s: its genesis key, or the key an OPEN installed this term (the entry in
// opened_keys whose tag the slot's cursor names). Null for a keyless slot, or for an opened one whose entry here is
// not the one the state names (never on one chain's line of states: callers refuse it as CORRUPT_STATE).
// A ROOT_CHANGE's key (the cursor names a changed one) comes before the genesis key it replaced.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN const uint8_t* root_key(const State<R,S,H>& s, const Genesis<R>& genesis, uint32_t a) {
  const Cursor& c = s.roots[a];
  if (cursor_changed(c)) {
    const ChangedKey* e = changed_key(c, a);
    return e ? e->key : nullptr;
  }
  if (c.keyed) return genesis.keys[a];
  if (!c.opened) return nullptr;
  const auto* k = opened_key_const(a);
  return k && k->tag == c.opened ? k->key : nullptr;
}
// The SLH-DSA half of account a's root (32 bytes), or null for a Falcon-only root (an all-zero half) and wherever
// root_key gives none (callers ask root_key first). A root with a half is "paired": its root-signed requests go
// through a backup context.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN const uint8_t* root_slh(const State<R,S,H>& s, const Genesis<R>& genesis, uint32_t a) {
  const Cursor& c = s.roots[a];
  const uint8_t* slh = nullptr;
  if (cursor_changed(c)) {
    const ChangedKey* e = changed_key(c, a);
    slh = e ? e->slh : nullptr;
  } else if (c.keyed) {
    slh = genesis.slh[a];
  } else if (c.opened) {
    const auto* k = opened_key_const(a);
    if (k && k->tag == c.opened) slh = k->slh;
  }
  return slh && any_byte(slh, SLH_KEY_BYTES) ? slh : nullptr;
}
