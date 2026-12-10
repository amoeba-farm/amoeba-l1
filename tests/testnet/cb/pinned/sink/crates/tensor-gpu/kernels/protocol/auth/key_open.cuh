// Part of auth.cuh, included only from there (inside namespace tc::auth).
// KEY and OPEN (apply_key): key hashes, the opened root, OPEN_PAIR and ROOT_CHANGE, pending parts, and
// opening deposits.

// KEY and OPEN (docs/keys-and-identity.md; auth_wire.cuh), after apply_with's parse, chain
// id, market, account and consistency checks, in the same order of rules: every refusal before the first change.
// KEY: unsigned; its part is kept in the pending table under its key hash (a part already there for that hash
// and index replaces nothing). It takes a position and uses no nonce; its result is kept with root 2, so a
// resent part is applied again (and changes nothing). When an entry's second part arrives the joined key must
// hash to the entry's hash, else the entry is dropped (junk under someone's hash cannot hold it).
// OPEN: root nonce 0, signed by the key whose hash its body names; a retry of an applied OPEN is answered from
// the results ring as any root request's. The slot must be keyless (else ACCOUNT_TAKEN), both parts pending
// (else KEY_INCOMPLETE) and funded for the key by an opening deposit (else UNFUNDED: open_funded). The signature is checked with the key where its parts lie (BAD_SIGNATURE: nothing
// changes, the parts stay); then the key is written to this validator's opened_keys entry of the slot, the slot's
// cursor names it (Cursor.opened) and moves to 1, which makes the slot keyed, the state's opened root takes it
// (opened_step: so the state root binds who owns the slot), and the entry is dropped. In the next term the key is
// in the genesis like any root's.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void key_hash(const uint8_t* part0, const uint8_t* part1, uint8_t out[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, part0, KEY_PART_BYTES); sha_update(&h, part1, 897 - KEY_PART_BYTES);
  sha_final(&h, out);
}
// One applied OPEN into the opened root: sha256("amoeba/tensor/opened/v1" || root || account (u32 LE) || sha256(key))
// (commitment_v2_model.py opened_step).
TC_CONST uint8_t OPENED_DOMAIN[32] = "amoeba/tensor/opened/v1";
TC_FN void opened_step(uint8_t root[32], uint32_t account, const uint8_t hash[32]) {
  Sha256 h; sha_init(&h); sha_update(&h, OPENED_DOMAIN, 32); sha_update(&h, root, 32); hash_u32(h, account);
  sha_update(&h, hash, 32); sha_final(&h, root);
}
// An OPEN_PAIR and a ROOT_CHANGE into the opened root (docs/keys-and-identity.md):
// sha256(domain || root || account (u32 LE) || sha256(Falcon key) || SLH key), domain "amoeba/tensor/opened-pair/v1"
// (an OPEN_PAIR) or "amoeba/tensor/root-change/v1" (a ROOT_CHANGE, its SLH key all zero for a Falcon-only root). An OPEN
// steps as it did (opened_step), so a term with only OPENs keeps its opened root.
TC_CONST uint8_t OPENED_PAIR_DOMAIN[32] = "amoeba/tensor/opened-pair/v1";
TC_CONST uint8_t ROOT_CHANGE_DOMAIN[32] = "amoeba/tensor/root-change/v1";
TC_FN void pair_step(uint8_t root[32], bool change, uint32_t account, const uint8_t hash[32], const uint8_t* slh) {
  Sha256 h; sha_init(&h); sha_update(&h, change ? ROOT_CHANGE_DOMAIN : OPENED_PAIR_DOMAIN, 32); sha_update(&h, root, 32);
  hash_u32(h, account); sha_update(&h, hash, 32); sha_update(&h, slh, SLH_KEY_BYTES); sha_final(&h, root);
}
// An applied KEY part at `position` into the pending table (apply_key's KEY effect; parallel/admit.cuh's mixed
// window applies a window's parts with it, in their order, after their positions are known).
TC_FN uint32_t pending_way(const PendingKey* bucket, uint32_t slot, const uint8_t named[32]) {
  for (uint32_t i = 0; i < PENDING_WAYS; ++i)
    if (bucket[i].at && bucket[i].slot == slot && equal(bucket[i].hash, named, 32)) return i;
  return PENDING_WAYS;
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN uint32_t pending_entry(const State<R,S,H>& s, uint32_t slot, const uint8_t named[32]) {
  const uint32_t first = (slot % PENDING_BUCKETS) * PENDING_WAYS;
  const uint32_t way = pending_way(s.pending + first, slot, named);
  return way == PENDING_WAYS ? PENDING_KEYS : first + way;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void pending_bucket_part(PendingKey* bucket, uint32_t slot, const uint8_t* body,
                                                        uint64_t index, uint64_t position) {
  const uint8_t* named = body;
  uint32_t entry = pending_way(bucket, slot, named);
  if (entry == PENDING_WAYS) {
    entry = 0;
    for (uint32_t i = 0; i < PENDING_WAYS; ++i) {
      if (!bucket[i].at) { entry = i; break; }
      if (bucket[i].at < bucket[entry].at) entry = i;
    }
    auto& e = bucket[entry];
    e = {}; e.at = position; e.slot = slot;
    for (uint32_t i = 0; i < 32; ++i) e.hash[i] = named[i];
  }
  auto& e = bucket[entry];
  const uint8_t bit = uint8_t(1u << index);
  if (!(e.have & bit)) {
    for (uint32_t i = 0; i < KEY_PART_BYTES; ++i) e.part[index][i] = body[KEY_HASH_BYTES + i];
    e.have |= bit;
    if (e.have == 3) {
      uint8_t joined[32];
      key_hash<R,S,H>(e.part[0], e.part[1], joined);
      if (!equal(joined, e.hash, 32)) e = {};
    }
  }
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void pending_part(State<R,S,H>& s, uint32_t slot, const uint8_t* body, uint64_t index, uint64_t position) {
  pending_bucket_part<R,S,H>(s.pending + (slot % PENDING_BUCKETS) * PENDING_WAYS, slot, body, index, position);
}
// Opening deposits (docs/bridge.md, "Opening deposits"; 8 December 2026: a small deposit is
// required to open an account slot). A keyless slot is funded by an opening deposit (bridge_chain.cuh: a kind-12
// deposit whose body names the key it is for, observed against that key's Solana recipient), which credits the slot
// and binds it to the key: Cursor.revoked of a KEYLESS slot holds funding_tag of the key's hash (a keyless slot takes
// no root request, so it has no revocation watermark; the word is committed and carried with the cursor, as the
// watermark is). OPEN and OPEN_PAIR install a key only into a slot an opening deposit funded for that key (else
// UNFUNDED, no position) and set the word back to 0, the watermark of an account with no revocation. Any nonzero
// deposit opens: no minimum. A test network's faucet build (TC_TEST_FAUCET and the genesis flag) opens unfunded, as
// before: its deposits are root-signed CASH requests of an opened account.
TC_FN uint64_t funding_tag(const uint8_t hash[32]) { return opened_tag(hash); }
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool open_funded(const State<R,S,H>& s, uint32_t a, const uint8_t hash[32]) {
#if TC_COLLATERAL && TC_FORMAT_B
  if (TC_TEST_FAUCET && s.market.test_faucet) return true;
  // Only an applied funding event that credited the slot sets the word (an opening deposit, received > 0, or an
  // opening transfer, bridge_chain.cuh apply_transfer_credit: received stays 0), and the OPEN clears it.
  return s.roots[a].revoked != 0 && s.roots[a].revoked == funding_tag(hash);
#else
  (void)s; (void)a; (void)hash;
  return true;  // no bridge in this build: nothing could fund a slot
#endif
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_key(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                   const Parsed& p, Result& result, Scratch& scratch) {
  uint8_t id[32]; Sha256 hash;
  const uint8_t request_domain[32] = "amoeba/tensor/request/v1";
  sha_init(&hash); sha_update(&hash, request_domain, 32); sha_update(&hash, bytes, p.signed_len); sha_final(&hash, id);
  const uint32_t entry = pending_entry(s, p.account, p.body);  // the parts of the named key for this slot
  // OPEN_PAIR (docs/keys-and-identity.md): an OPEN whose body also names the root's SLH-DSA half (not all zero:
  // MALFORMED; a Falcon-only account opens with OPEN).
  const bool open = p.kind == OPEN || p.kind == OPEN_PAIR;
  if (open) {
    for (uint32_t i = 0; i < s.receipt_count; ++i) {
      const auto& old = s.receipts[i];
      // An exact retry of an applied OPEN is answered; any other root request at nonce 0 of the slot (a genesis
      // root's first grant) leaves it to ACCOUNT_TAKEN below.
      if (old.account == p.account && old.root == 1u && old.nonce == p.nonce && equal(old.request, id, 32)) {
        result = old.result; return RETRY;
      }
    }
    // Falcon deprecated: an OPEN or OPEN_PAIR is signed by the Falcon key it installs, which proves nothing any more.
    if (scheme_deprecated(s, SCHEME_FALCON)) return SCHEME_REFUSED;
    if (root_keyed(s, p.account)) return ACCOUNT_TAKEN;
    if (p.kind == OPEN_PAIR && !any_byte(p.body + 32, SLH_KEY_BYTES)) return MALFORMED;
    if (entry == PENDING_KEYS || s.pending[entry].have != 3) return KEY_INCOMPLETE;
    if (s.roots[p.account].next) return ALREADY_EXECUTED;  // (a keyless slot's cursor is 0: not reached)
    if (!open_funded(s, p.account, s.pending[entry].hash)) return UNFUNDED;
  }
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  if (open) {
    // The two parts lie end to end (part[2][KEY_PART_BYTES]): the 897 key bytes from part 0's first. Checked where
    // they are, so a refused OPEN writes nothing anywhere.
    static_assert(sizeof(PendingKey::part) == 2 * KEY_PART_BYTES && 2 * KEY_PART_BYTES >= crypto::falcon::PUBLIC_BYTES,
                  "the parts hold the key end to end");
    const uint8_t* key = &s.pending[entry].part[0][0];
    if (p.signature[1] != 0 || !crypto::falcon::verify(key, crypto::falcon::PUBLIC_BYTES, bytes, p.signed_len,
                                                       p.signature, p.signature_len, scratch.falcon))
      return BAD_SIGNATURE;
  }
  // The term's cap on OPENs (PoolCounts.opened): the last refusal, so the count is the OPENs that applied.
  if (open && s.pools.opened >= OPENED_INSTALL_CAP) return KEY_POOL_FULL;
  OpenedKey* opening = open ? opened_key_alloc(p.account) : nullptr;
  if (open && !opening) return CORRUPT_STATE;
  if (open) ++s.pools.opened;
  result.kind = p.kind;
  const uint64_t position = ++s.market.executed;
  if (p.kind == KEY) {
    pending_part(s, p.account, p.body, p.nonce, position);
  } else {
    const auto& e = s.pending[entry];
    auto& kept = *opening;
    const uint64_t tag = opened_tag(e.hash);
    const uint8_t* key = &e.part[0][0];
    kept.tag = 0;
    __threadfence();
    for (uint32_t i = 0; i < crypto::falcon::PUBLIC_BYTES; ++i) kept.key[i] = key[i];
    for (uint32_t i = 0; i < sizeof(kept.opened_at); ++i) kept.opened_at[i] = uint8_t(position >> (8 * i));
    for (uint32_t i = 0; i < SLH_KEY_BYTES; ++i) kept.slh[i] = p.kind == OPEN_PAIR ? p.body[32 + i] : 0;
    __threadfence();
    kept.tag = tag;
    __threadfence();
    s.roots[p.account].opened = tag;
    if (p.kind == OPEN_PAIR) pair_step(s.opened_root, false, p.account, e.hash, p.body + 32);
    else opened_step(s.opened_root, p.account, e.hash);
    consume(s.roots[p.account]);
    s.roots[p.account].revoked = 0;  // the funding tag (open_funded): an account with no revocation from here on
    s.pending[entry] = {};
  }
  result.position = position;
  auto& saved = s.receipts[(position - 1) % H];
  saved = {}; saved.account = p.account; saved.root = open ? 1u : 2u;
  saved.nonce = p.nonce;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
