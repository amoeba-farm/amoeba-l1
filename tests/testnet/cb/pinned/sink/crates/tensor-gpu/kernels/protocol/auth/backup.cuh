// Part of auth.cuh, included only from there (inside namespace tc::auth).
// Backup contexts: the paired withdraw's piece table, the contexts' tree, opening a context, and SLH_PART.

// ---- Backup contexts (docs/keys-and-identity.md) -----------------
// The backup signature signs the request id in SLH-DSA's pure form with this context string.
TC_CONST uint8_t BACKUP_CONTEXT_STRING[14] = {'a','m','o','e','b','a','-','l','1',' ','r','o','o','t'};
// A paired root's CASH withdraw applies at its last SLH_PART, and its receipt keeps the piece's id (apply_slh_part:
// the reply is the piece's). The bridge sink (core_b_bridge_sink.cuh write_facts and release) needs the CASH request's
// own id, which the destination commitment and the release request are bound to. This table gives it back: one entry
// per receipt position, written right after the receipt, at (position - 1) % BACKUP_CASH_SLOTS. It holds at least as
// many positions as the receipt ring (BACKUP_CASH_SLOTS >= H, checked where it is written), so an entry lives at least
// as long as its receipt: the bridge finds every withdraw whose receipt it can still read. Sixteen times the ring
// (131,072 entries, 9 MiB at TC_HISTORY 8192), so a state bank running ahead of the bank the bridge reads (speculation,
// an admission replay) never reaches a position whose receipt is still kept there. An entry names its position and piece; piece -> root never varies (an SLH_PART's body starts with its root
// request's id), so whichever bank wrote it wrote the same bytes. Not consensus state, outside State (sizeof(State)
// unchanged). Written by the execution thread, read by the bridge between turns (the same stream); `position` is
// written last and cleared first, and a reader checks it on both sides of its copy.
#ifndef TC_BACKUP_CASH_SLOTS
#ifdef TC_HISTORY
#define TC_BACKUP_CASH_SLOTS (16u * TC_HISTORY)
#else
#define TC_BACKUP_CASH_SLOTS 131072u
#endif
#endif
constexpr uint32_t BACKUP_CASH_SLOTS = TC_BACKUP_CASH_SLOTS;
struct BackupCashEntry {
  uint64_t position;   // the receipt's position; 0: free or being written
  uint8_t piece[32];   // the last SLH_PART's id (the receipt's request)
  uint8_t root[32];    // the CASH request's id
};
__device__ BackupCashEntry backup_cash_table[BACKUP_CASH_SLOTS];
TC_FN void backup_cash_record(uint64_t position, const uint8_t piece[32], const uint8_t root[32]) {
  BackupCashEntry& e = backup_cash_table[(position - 1) % BACKUP_CASH_SLOTS];
  *reinterpret_cast<volatile uint64_t*>(&e.position) = 0;
  __threadfence();
  for (uint32_t i = 0; i < 32; ++i) { e.piece[i] = piece[i]; e.root[i] = root[i]; }
  __threadfence();
  *reinterpret_cast<volatile uint64_t*>(&e.position) = position;
}
// The CASH request id of the paired withdraw whose receipt at `position` names `piece`; false if the table has none.
TC_FN bool backup_cash_root(uint64_t position, const uint8_t piece[32], uint8_t out[32]) {
  if (!position) return false;
  const BackupCashEntry& e = backup_cash_table[(position - 1) % BACKUP_CASH_SLOTS];
  if (*reinterpret_cast<const volatile uint64_t*>(&e.position) != position) return false;
  __threadfence();
  uint8_t found[32];
  bool same = true;
  for (uint32_t i = 0; i < 32; ++i) { same = same && e.piece[i] == piece[i]; found[i] = e.root[i]; }
  __threadfence();
  if (!same || *reinterpret_cast<const volatile uint64_t*>(&e.position) != position) return false;
  for (uint32_t i = 0; i < 32; ++i) out[i] = found[i];
  return true;
}
// Their commitment (docs/keys-and-identity.md): a fixed tree over the
// BACKUP_CONTEXTS entries. Entry i's leaf: zero when free, else sha256("amoeba/tensor/backup-leaf/v1" || i (u32 LE) ||
// its BACKUP_COMMITTED bytes). A node: zero when both children are zero, else sha256("amoeba/tensor/backup-node/v1" ||
// left || right). State.backup_nodes keeps every node (node 1 the root); backup_touch rehashes entry i's leaf and the
// log2(BACKUP_CONTEXTS) nodes above it after every change of the entry; backup_root_whole computes the root from the
// entries alone (commitment's definition). seal folds the root while backup_count > 0.
TC_CONST uint8_t BACKUP_LEAF_DOMAIN[32] = "amoeba/tensor/backup-leaf/v1";
TC_CONST uint8_t BACKUP_NODE_DOMAIN[32] = "amoeba/tensor/backup-node/v1";
constexpr uint32_t backup_heights(uint32_t n) { return n <= 1 ? 1 : 1 + backup_heights(n >> 1); }
constexpr uint32_t BACKUP_HEIGHTS = backup_heights(BACKUP_CONTEXTS);   // the tree's levels, leaves to root
TC_FN bool zero32(const uint8_t* b) {
  uint8_t any = 0;
  for (uint32_t i = 0; i < 32; ++i) any |= b[i];
  return any == 0;
}
TC_FN void backup_leaf(const BackupContext& c, uint32_t i, uint8_t out[32]) {
  if (!c.at) { for (uint32_t j = 0; j < 32; ++j) out[j] = 0; return; }
  Sha256 h; sha_init(&h); sha_update(&h, BACKUP_LEAF_DOMAIN, 32); hash_u32(h, i);
  sha_update(&h, &c, BACKUP_COMMITTED); sha_final(&h, out);
}
TC_FN void backup_node(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
  if (zero32(left) && zero32(right)) { for (uint32_t j = 0; j < 32; ++j) out[j] = 0; return; }
  Sha256 h; sha_init(&h); sha_update(&h, BACKUP_NODE_DOMAIN, 32); sha_update(&h, left, 32); sha_update(&h, right, 32);
  sha_final(&h, out);
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void backup_touch(State<R,S,H>& s, uint32_t i) {
  uint32_t n = BACKUP_CONTEXTS + i;
  backup_leaf(s.backup[i], i, s.backup_nodes[n]);
  for (n >>= 1; n; n >>= 1) backup_node(s.backup_nodes[2 * n], s.backup_nodes[2 * n + 1], s.backup_nodes[n]);
}
// The tree's root from the entries alone, and how many are open (a fold over the leaves in order, one pending node a
// height: a free entry costs no hash, nor does a node over free entries only).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ uint32_t backup_root_whole(const State<R,S,H>& s, uint8_t root[32]) {
  constexpr uint32_t HEIGHTS = BACKUP_HEIGHTS;
  uint8_t pending[HEIGHTS][32];
  uint32_t open = 0;
  for (uint32_t i = 0; i < BACKUP_CONTEXTS; ++i) {
    uint8_t node[32];
    backup_leaf(s.backup[i], i, node);
    open += s.backup[i].at != 0;
    uint32_t height = 0;
    for (uint32_t k = i; k & 1; k >>= 1, ++height) backup_node(pending[height], node, node);
    for (uint32_t j = 0; j < 32; ++j) pending[height][j] = node[j];
  }
  for (uint32_t j = 0; j < 32; ++j) root[j] = pending[HEIGHTS - 1][j];
  return open;
}
// A context entry that changed: its leaf and path, and the count of open ones (`was_open`: it was open before).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void backup_changed(State<R,S,H>& s, const BackupContext& c, bool was_open) {
  const uint32_t i = uint32_t(&c - s.backup);
  if (was_open && !c.at) --s.backup_count;
  if (!was_open && c.at) ++s.backup_count;
  backup_touch(s, i);
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN BackupContext* backup_find(State<R,S,H>& s, uint32_t account) {
  const uint32_t bucket = (account % BACKUP_BUCKETS) * BACKUP_WAYS;
  for (uint32_t i = bucket; i < bucket + BACKUP_WAYS; ++i)
    if (s.backup[i].at && s.backup[i].account == account) return &s.backup[i];
  return nullptr;
}
// A new context's entry: a free one of the account's bucket, else its one opened longest ago.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN BackupContext& backup_take(State<R,S,H>& s, uint32_t account) {
  const uint32_t bucket = (account % BACKUP_BUCKETS) * BACKUP_WAYS;
  uint32_t entry = bucket;
  for (uint32_t i = bucket; i < bucket + BACKUP_WAYS; ++i) {
    if (!s.backup[i].at) { entry = i; break; }
    if (s.backup[i].at < s.backup[entry].at) entry = i;
  }
  return s.backup[entry];
}
// A root-signed request of a paired account whose Falcon signature, nonce and every rule before its effects passed:
// it opens (or replaces) the account's backup context at its own position, uses no root nonce, and is answered
// AWAITING_BACKUP. An exact retry while its context is open is answered from the context (RETRY, no position). Its
// receipt has root 2 (no retry ever matches it in the ring: the context answers it, and once the request applied, the
// ring holds its real result under root 1).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission backup_open(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                     const Parsed& p, const uint8_t id[32], Result& result) {
  BackupContext* open = backup_find(s, p.account);
  if (open && open->nonce == p.nonce && equal(open->id, id, 32)) { result = open->opened; return RETRY; }
  if (p.signed_len > BACKUP_SIGNED_BYTES) return CORRUPT_STATE;
  BackupContext& c = open ? *open : backup_take(s, p.account);
  const bool was_open = c.at != 0;
  const uint64_t position = ++s.market.executed;
  c = {};
  c.at = position; c.nonce = p.nonce; c.account = p.account; c.length = p.signed_len;
  for (uint32_t i = 0; i < 32; ++i) c.id[i] = id[i];
  r_commitment(bytes, c.r_commit);
  for (uint32_t i = 0; i < p.signed_len; ++i) c.bytes[i] = bytes[i];
  backup_changed(s, c, was_open);   // its leaf and path (`opened` below is not committed)
  result = {}; result.kind = p.kind; result.control = AWAITING_BACKUP; result.position = position;
  auto& saved = s.receipts[(position - 1) % H];
  saved = {}; saved.account = p.account; saved.root = 2; saved.nonce = p.nonce;
  for (uint32_t i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  c.opened = result;
  return APPLIED;
}
// SLH_PART (auth_wire.cuh): one piece of the backup signature of the account's open context. Refused with no position
// and nothing changed (BACKUP_REFUSED) when the account has no open context, the piece names another request or comes
// out of order, or the context's nonce is no longer the account's next; BAD_SIGNATURE when the piece does not verify
// (crypto::slh_dsa::piece_check, run on a copy of the context's state, kept only when it accepts), or when piece 0's R
// (its first 16 bytes) does not give the R commitment the root request carried (auth_wire.cuh r_commitment_of). A piece that verified and is not the last takes its
// position (AWAITING_BACKUP). The last one, once the whole signature verified, takes no position here: it hands back the
// root request (its signed bytes and a two-byte placeholder signature, in `request`, `request_length` bytes), which
// apply_with then applies at the position it takes, with its Falcon signature (checked when the context opened) not
// checked again; the context is dropped once it applied, and stays as it was when it is refused.
// Every piece that took a position, the last one too, is kept in the results ring under its own request id (`piece_id`,
// root 2: no root request's retry matches it), and its event leaf binds that id: the reply, receipt and row proof its
// sender waits on are the piece's, the last one's carrying the root request's result (docs/keys-and-identity.md).
// An exact retry of the LAST piece still kept there is answered RETRY with
// its result, before any other rule (its context is gone by then); an earlier piece sent again stays BACKUP_REFUSED (out
// of order), which a client's resend logic reads as taken already (traffic/fixture.py send_root).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_slh_part(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                        const Parsed& p, Result& result, uint8_t* request,
                                                        uint32_t& request_length, uint8_t piece_id[32]) {
  request_length = 0;
  {
    Sha256 hash; const uint8_t request_domain[32] = "amoeba/tensor/request/v1";
    sha_init(&hash); sha_update(&hash, request_domain, 32); sha_update(&hash, bytes, p.signed_len);
    sha_final(&hash, piece_id);
  }
  if (!root_keyed(s, p.account)) return UNKNOWN_ACCOUNT;
  if (p.session + 1 == SLH_PIECES)
    for (uint32_t i = 0; i < s.receipt_count; ++i) {
      const auto& old = s.receipts[i];
      if (old.account == p.account && old.root == 2u && old.nonce == p.nonce && equal(old.request, piece_id, 32)) {
        result = old.result; return RETRY;
      }
    }
  if (!root_key(s, genesis, p.account)) return CORRUPT_STATE;
  const uint8_t* slh = root_slh(s, genesis, p.account);
  BackupContext* c = backup_find(s, p.account);
  const Cursor& cursor = s.roots[p.account];
  if (!slh || !c || c->nonce != p.nonce || cursor.exhausted || cursor.next != c->nonce || !equal(c->id, p.body, 32) ||
      p.session != c->pieces) return BACKUP_REFUSED;
  crypto::slh_dsa::PieceState st = c->piece;
  const uint8_t* piece = p.body + 32;
  const uint32_t length = p.body_len - 32;
  if (p.session == 0) {
    uint8_t commitment[R_COMMIT_BYTES];
    r_commitment_of(piece, commitment);
    if (!equal(commitment, c->r_commit, R_COMMIT_BYTES)) return BAD_SIGNATURE;
    crypto::slh_dsa::pieces_begin(st, slh, BACKUP_CONTEXT_STRING, sizeof(BACKUP_CONTEXT_STRING), c->id, 32, piece);
  }
  if (!crypto::slh_dsa::piece_check(st, slh, uint32_t(p.session), piece, length)) return BAD_SIGNATURE;
  if (p.session + 1 == SLH_PIECES) {
    if (!crypto::slh_dsa::pieces_done(st) || c->length > BACKUP_SIGNED_BYTES) return BAD_SIGNATURE;
    for (uint32_t i = 0; i < c->length; ++i) request[i] = c->bytes[i];
    request[c->length] = 2; request[c->length + 1] = 0; request[c->length + 2] = 0; request[c->length + 3] = 0;
    request_length = c->length + 4;
    return APPLIED;
  }
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  const uint64_t position = ++s.market.executed;
  c->piece = st; ++c->pieces;
  backup_changed(s, *c, true);
  result = {}; result.kind = SLH_PART; result.control = AWAITING_BACKUP; result.position = position;
  auto& saved = s.receipts[(position - 1) % H];
  saved = {}; saved.account = p.account; saved.root = 2; saved.nonce = p.nonce;
  for (uint32_t i = 0; i < 32; ++i) saved.request[i] = piece_id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
