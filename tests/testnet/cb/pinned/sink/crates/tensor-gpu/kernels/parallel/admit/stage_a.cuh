// Part of admit.cuh, included only from there (inside namespace tc::parallel::wadmit; under #if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR).
// The run's retry ring (ring_hash, ring_build, ring_find), the request hash, verification facts and control
// kinds, and stage A (admit_static: every request on its own lane).

TC_FN uint32_t ring_hash(uint32_t account, uint32_t root, uint64_t session, uint64_t nonce) {
  uint64_t x = (uint64_t(account) << 1 | root) * 0x9e3779b97f4a7c15ull ^ session * 0xc2b2ae3d27d4eb4full ^ nonce;
  x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29; x *= 0x94d049bb133111ebull; x ^= x >> 32;
  return uint32_t(x);
}
// The ring's entries a request's retry scan can match: account, root and nonce, and the session
// for a session's request (apply_with). Placement points (root 2) match no request.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN uint32_t ring_key_of(const auth::Receipt& r) { return ring_hash(r.account, r.root, r.root ? 0 : r.session, r.nonce); }
struct ReceiptLease;
template<uint32_t H>
TC_FN const auth::Receipt& opening_receipt(const auth::Receipt* candidate, uint32_t slot, const ReceiptLease* lease);

template<bool Borrow = false,uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void ring_build(const auth::State<R,S,H>* s, Work<R,S,H>* a, uint32_t rc, GridGroup grid, const ReceiptLease* lease=nullptr) {
  for (uint32_t j = grid.rank(); j < rc; j += grid.size()) {
    const auth::Receipt& r = Borrow ? opening_receipt<H>(s->receipts, j, lease) : s->receipts[j];
    if (r.root > 1) continue;
    uint32_t slot = ring_key_of<R,S,H>(r) & (2 * H - 1);
    while (atomicCAS(&a->table[slot], 0u, j + 1) != 0u) slot = (slot + 1) & (2 * H - 1);
  }
}
template<bool Borrow = false,uint32_t R,uint32_t S,uint32_t H>
TC_FN uint32_t ring_find(const auth::State<R,S,H>* s, const Work<R,S,H>* a, uint32_t account, uint32_t root, uint64_t session,
                         uint64_t nonce, const ReceiptLease* lease=nullptr) {
  uint32_t best = 0xffffffffu, n = 0;
  for (uint32_t slot = ring_hash(account, root, root ? 0 : session, nonce) & (2 * H - 1); a->table[slot]; slot = (slot + 1) & (2 * H - 1)) {
    const uint32_t j = a->table[slot] - 1;
    const auth::Receipt& r = Borrow ? opening_receipt<H>(s->receipts, j, lease) : s->receipts[j];
    if (r.account == account && r.root == root && r.nonce == nonce && (root || r.session == session)) { ++n; if (j < best) best = j; }
  }
  return n == 0 ? 0 : n == 1 ? best + 1 : MANY;
}
// The first position after `base` whose receipt goes to ring slot j: that event overwrites it.
template<uint32_t H> TC_FN uint64_t slot_reused_at(uint64_t base, uint32_t j) { return base + 1 + ((j + H - uint32_t(base % H)) % H); }

// The request hash apply_with takes (SHA-256 of the 32-byte domain "amoeba/tensor/request/v1" and
// the signed bytes), computed with the message words read 4 bytes at a time and the schedule in
// registers: the same 32 bytes as sha_update / sha_final, without their byte-at-a-time buffer in
// local memory (P3.4: the in-order admission's largest piece). Bytes 4-aligned (a Request's).
TC_FN uint32_t request_word(const uint8_t* b, uint32_t n, uint32_t k, bool aligned) {
  const uint32_t L = 32 + n;
  if (k >= 32 && k + 4 <= L && aligned) {
    const uint32_t v = *reinterpret_cast<const uint32_t*>(b + (k - 32));
    return __byte_perm(v, 0, 0x0123);
  }
  constexpr char domain[] = "amoeba/tensor/request/v1";
  uint32_t w = 0;
  for (uint32_t t = 0; t < 4; ++t) {
    const uint32_t q = k + t;
    uint32_t byte = 0;
    if (q < 32) byte = q < sizeof(domain) - 1 ? uint8_t(domain[q]) : 0;
    else if (q < L) byte = b[q - 32];
    else if (q == L) byte = 0x80;
    w = w << 8 | byte;
  }
  return w;
}
static __device__ __noinline__ void request_id(const uint8_t* b, uint32_t n, uint8_t* out) {
  const uint32_t L = 32 + n, blocks = (L + 9 + 63) / 64;
  const bool aligned = !(reinterpret_cast<uintptr_t>(b) & 3);
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  for (uint32_t blk = 0; blk < blocks; ++blk) {
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = request_word(b, n, blk * 64 + 4 * i, aligned);
    if (blk + 1 == blocks) { w[14] = uint32_t(uint64_t(L) * 8 >> 32); w[15] = uint32_t(uint64_t(L) * 8); }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      uint32_t wi;
      if (i < 16) wi = w[i];
      else {
        const uint32_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
        const uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3), s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
        wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
      }
      const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[i] + wi;
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = uint8_t(h[i] >> 24); out[4 * i + 1] = uint8_t(h[i] >> 16); out[4 * i + 2] = uint8_t(h[i] >> 8); out[4 * i + 3] = uint8_t(h[i]);
  }
}
#if defined(TC_PARSED_TRADE_ID) && TC_PARSED_TRADE_ID
// Expanded SHA-256 schedule[i]+K[i] for the last parsed TRADE block, eight reserved
// zero bytes followed by SHA padding at byte 200 and a length of 1600 bits.
TC_CONST uint32_t TRADE_FINAL_KW[64] = {
    0x428a2f98u, 0x71374491u, 0x35c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf7b4u,
    0xe49b69c1u, 0x04a66787u, 0x8fc19dc6u, 0x381234adu, 0x2e097c6fu, 0xc59e2e90u, 0x7eb0b81cu, 0x58cac175u,
    0xb4070696u, 0xe398bf09u, 0x10153759u, 0x62cd1328u, 0x882c4e61u, 0xb39bd8bau, 0x1376884fu, 0xdb52cd40u,
    0x02b68165u, 0x99bb81e3u, 0x6a4bc7d2u, 0x78e85dc6u, 0x34e08e66u, 0xa81a7d6du, 0x9fa4c3f4u, 0x2c659022u,
    0x6da2cffdu, 0x8b61f9c5u, 0xab762ddeu, 0x4bd19cdfu, 0xb7aa176eu, 0xd3fb7446u, 0xd0c49f18u, 0x24b3cbb9u,
    0x15421a03u, 0x9db77cd6u, 0x46f46624u, 0x057b2992u, 0x0fff5fa1u, 0xca37634bu, 0x41d1e69fu, 0xa29c1d84u,
    0xf9ff234bu, 0x4779c214u, 0x9e0cf439u, 0x09a13e0au, 0x65a39d25u, 0x87d195a2u, 0x8d975711u, 0xa46021ddu};

// auth::parse validates the domain, signed length and reserved[2] before this
// call. Input comes from an aligned auth::Request. The first state is the
// compression of request-domain[32] || auth-domain[32] with the standard IV.
static __device__ __noinline__ void parsed_trade_id(const auth::Request& rq, uint8_t* out) {
  static_assert(alignof(auth::Request) >= 4 && offsetof(auth::Request, bytes) == 0);
  static_assert(auth::HEADER_BYTES == 104 && sizeof(TxVector) == 64);
  uint32_t h[8] = {
    0x33d901adu, 0x25f76961u, 0x49ed13bcu, 0x828c3a7au, 0xd5ba92f4u, 0xad6e4aa3u, 0xf436897cu, 0xb5d1ab0cu};
#pragma unroll 1
  for (uint32_t blk = 0; blk < 2; ++blk) {
    const uint32_t* input = reinterpret_cast<const uint32_t*>(rq.bytes + 32 + blk * 64);
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = __byte_perm(input[i], 0, 0x0123);
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      uint32_t wi;
      if (i < 16) wi = w[i];
      else {
        const uint32_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
        const uint32_t s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3), s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
        wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
      }
      const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[i] + wi;
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  {
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + TRADE_FINAL_KW[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = uint8_t(h[i] >> 24); out[4 * i + 1] = uint8_t(h[i] >> 16); out[4 * i + 2] = uint8_t(h[i] >> 8); out[4 * i + 3] = uint8_t(h[i]);
  }
}
#endif
// FactVerification::verify's decision (parallel/auth.cuh), its byte compares made 4 bytes at a time
// where both sides are 4-aligned: the fact's verdict when it binds this request and key, else the
// scalar verification.
using auth::same_bytes;
TC_FN bool fact_matches(const VerificationFact& fact, bool root, const uint8_t* key, const auth::Request& rq) {
  const uint32_t key_len = root ? crypto::falcon::PUBLIC_BYTES : 32u;
  if (fact.profile != (root ? 1u : 2u)) return false;
  const auto& wire = fact.wire();
  return wire.length == rq.length && same_bytes(fact.key, key, key_len) &&
      (&wire == &rq || same_bytes(wire.bytes, rq.bytes, rq.length));
}
TC_FN bool fact_verify(const VerificationFact& fact, bool root, const uint8_t* key, const auth::Request* rq,
                       const auth::Parsed& p, auth::Scratch& scratch, const auth::SessionTable* table = nullptr) {
  if (fact_matches(fact, root, key, *rq)) return fact.valid;
  auth::ScalarVerification scalar; return scalar.verify(root, key, rq->bytes, rq->length, p, scratch, table);
}

TC_FN const uint8_t* grant_payload(const auth::Request& request) {
  return request.bytes + auth::HEADER_BYTES + (auth::read32(request.bytes + 64) == auth::GRANT_KEYED ? 32 : 0);
}
TC_FN bool falcon_grant(const auth::Request& request) {
  return auth::read32(request.bytes + 64) == auth::GRANT_KEYED &&
         request.bytes[auth::HEADER_BYTES] == auth::SCHEME_FALCON;
}

TC_FN bool control_kind(uint32_t kind) {
#if TC_COLLATERAL
  return kind != auth::TRADE && kind != auth::CASH;
#else
  return kind != auth::TRADE;
#endif
}

template<uint32_t R>
TC_FN bool control_boundary(const auth::Request& rq, const auth::Genesis<R>& genesis, uint32_t market) {
#if TC_MARKET_TRANSFER
  if (auth::transfer_barrier(rq.bytes,rq.length)) return true;
#endif
#if TC_SETTLEMENT
  if (settle::is_import(rq.bytes, rq.length)) return true;
#endif
#if TC_WORM_GUARD
  if (worm::is_worm(rq.bytes, rq.length)) return true;
#endif
  if (rq.length < auth::HEADER_BYTES || !control_kind(auth::read32(rq.bytes + 64))) return false;
  auth::Parsed p;
#if TC_UNIFIED
  // The unified engine: a request's market names a section, not the chain (apply_with checks no market; contract 14.1).
  (void)market;
  return auth::parse(rq.bytes, rq.length, p) && control_kind(p.kind) && p.account < R &&
         auth::equal(rq.bytes + 32, auth::signing_chain(genesis.id), 32);
#else
  return auth::parse(rq.bytes, rq.length, p) && control_kind(p.kind) && p.account < R && p.market == market &&
         auth::equal(rq.bytes + 32, auth::signing_chain(genesis.id), 32);
#endif
}

#if TC_CB_REFUSED_CONTROLS
// Whether a control (control_boundary true) is refused by apply_with on every state that extends `s` without an
// OPEN or a KEY between (TC_CB_REFUSED_CONTROLS): a GRANT or REVOKE whose slot is keyless (UNKNOWN_ACCOUNT), whose
// root signature is bad (BAD_SIGNATURE: apply_with verifies before any nonce rule), or whose root nonce is below
// s's cursor (the cursor only grows). The signature's verdict is the request's own, kept in `control` (control_at).
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool refused_control(const auth::State<R,S,H>* s, const auth::Genesis<R>* genesis, const auth::Request* rq,
                           const VerificationFact* fact, auth::Scratch* scratch, uint8_t* control) {
  auth::Parsed p;
  if (!auth::parse(rq->bytes, rq->length, p) || (p.kind != auth::GRANT && p.kind != auth::REVOKE) || p.account >= R)
    return false;
  // A market with a deprecated scheme (auth.cuh scheme_deprecated) answers its controls in another order (SCHEME_REFUSED
  // before any signature): apply_with decides them.
  if (s->deprecated) return false;
  if (!auth::root_keyed(*s, p.account)) return true;
  if (!(*control & CONTROL_CHECKED)) {
    // The root key the state names (auth.cuh root_key: a genesis root or an OPEN's key); none counts as refused.
    const uint8_t* rkey = auth::root_key(*s, *genesis, p.account);
    const bool good = rkey && fact_verify(*fact, true, rkey, rq, p, *scratch);
    *control = uint8_t(*control | CONTROL_CHECKED | (good ? 0 : CONTROL_BAD_SIGNATURE));
  }
  if (*control & CONTROL_BAD_SIGNATURE) return true;
  const auto& cursor = s->roots[p.account];
  return !cursor.exhausted && p.nonce < cursor.next;
}
#endif

// A Falcon session's request decided by its fact (parallel/auth.cuh FALCON_SESSION_PROFILE): true, with the fact's
// answer in `valid`, when the fact was checked (FALCON_VERIFIED) and is of exactly the request's bytes, of session slot
// `session`, and its key is the one that slot's session names in this state's table (auth::falcon_key_read: tag equal
// to the session's key hash, unchanged across the comparison). False: the request is decided in order.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN bool falcon_fact_decides(const auth::State<R,S,H>& s, uint32_t session, const auth::Request& rq,
                               const VerificationFact& fact, bool& valid) {
  if (!fact.falcon_verified() || fact.session != session || session >= s.session_count) return false;
  const auto& wire = fact.wire();
  const auto& signer = s.sessions[session];
  if (wire.length != rq.length || (&wire != &rq && !same_bytes(wire.bytes, rq.bytes, rq.length)) ||
      !same_bytes(fact.key_hash, signer.key, 32) || !auth::falcon_key_tag_present(signer, session)) return false;
  valid = fact.valid != 0;
  return true;
}

// A: one request on its own lane, against the run's starting state (its sessions, keys and ring).

// Only the provisional grant route sees a raw key without a prepared table.
template<bool Pending> struct VirtualGrantSigner {
#if TC_CB_LAZY_KEY_TABLES
  using Key = const uint8_t*;
#else
  using Key = const auth::SessionTable*;
#endif
};
template<> struct VirtualGrantSigner<true> {
  using Key = const uint8_t*;
};

template<bool PendingGrants = false,uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void admit_static(const auth::State<R,S,H>* s, const auth::Genesis<R>* genesis,
    const auth::Request* rq, const VerificationFact* fact, auth::Scratch* scratch, Work<R,S,H>* a, uint32_t i,
    bool lookup_ring=true, uint32_t virtual_slot=S,
    typename VirtualGrantSigner<PendingGrants>::Key virtual_signer=nullptr, int virtual_falcon=-1) {
  a->key[i] = NO_CHAIN; a->ring[i] = 0; a->flags[i] = 0; a->assume[i] = 0; a->match[i] = 0; a->code[i] = PASS;
  auto refuse = [&](auth::Admission reason) {
    a->code[i] = a->adm[i] = reason;
    atomicOr(&a->static_refused, 1u);
  };
#if TC_MARKET_TRANSFER
  if (auth::transfer_barrier(rq->bytes,rq->length)) { a->key[i]=BARRIER; return; }
#endif
#if TC_SETTLEMENT
  if (settle::is_import(rq->bytes, rq->length)) { a->key[i] = BARRIER; return; }
#endif
#if TC_COLLATERAL && TC_FORMAT_B
  // A kind-12 request (apply_with hands it to apply_bridge_deposit before any parse): one it refuses is a static
  // refusal here (the walk keeps it in the run, prefix.cuh walk_slots_barrier); one that applies, a barrier.
  if (tc::bridge_chain::is_deposit(rq->bytes, rq->length)) {
    const auto refused = auth::deposit_refusal(*s, *genesis, rq->bytes, rq->length, *scratch);
    if (refused == auth::APPLIED || refused == auth::CORRUPT_STATE) a->key[i] = BARRIER;
    else refuse(refused);
    return;
  }
#if TC_SPOT || TC_UNIFIED
  // Kind 23 on a spot market (bridge_chain.cuh deposit_refusal takes it): as kind 12. The unified engine's too (its
  // rows' amba).
  if (tc::bridge_chain::is_fund(rq->bytes, rq->length)) {
    const auto refused = auth::deposit_refusal(*s, *genesis, rq->bytes, rq->length, *scratch);
    if (refused == auth::APPLIED || refused == auth::CORRUPT_STATE) a->key[i] = BARRIER;
    else refuse(refused);
    return;
  }
#endif
#if TC_WORM_VM && !TC_UNIFIED_WORM_VM
  // Kind 23 WORM_FUND (worm/worm_vm_fund.cuh), as kind 12: one its admission refuses is a static refusal, else a barrier
  // (its bank rules run in the scalar walk).
  if (tc::bridge_chain::is_fund(rq->bytes, rq->length)) {
    const auto refused = auth::fund_refusal(*s, *genesis, rq->bytes, rq->length, *scratch);
    if (refused == auth::APPLIED || refused == auth::CORRUPT_STATE) a->key[i] = BARRIER;
    else a->code[i] = a->adm[i] = refused;
    return;
  }
#endif
#endif
#if TC_WORM_GUARD
  if (worm::is_worm(rq->bytes, rq->length)) { a->key[i] = BARRIER; return; }
#endif
  auth::Parsed p;
#if TC_CB_FROZEN_TRADE_FACTS && TC_CB_FROZEN_TRADE_PROJECTION
  const bool frozen_trade = (fact->profile == 2 && fact->session_pad == VerificationFact::FROZEN) ||
      (fact->falcon_verified() && fact->borrowed());
  if (frozen_trade &&
      fact->wire().length == rq->length && &fact->wire() == rq) {
    // prepare_fact parsed this same sealed TRADE in this execution. Its
    // embedded market, account and nonce equal their header counterparts.
    static_assert(offsetof(TxVector, market) == 4 && offsetof(TxVector, nonce) == 24 &&
                  offsetof(TxVector, target) == 32 && offsetof(TxVector, reserved) == 40);
    p.kind = auth::TRADE;
    p.body = rq->bytes + auth::HEADER_BYTES;
    p.body_len = sizeof(TxVector);
    p.signed_len = auth::HEADER_BYTES + p.body_len;
    p.signature = rq->bytes + p.signed_len + 2;
    p.signature_len = rq->length - p.signed_len - 2;
    __builtin_memcpy(&p.trade, p.body, sizeof(TxVector));
    p.market = p.trade.market;
    p.account = p.trade.account;
    p.nonce = p.trade.nonce;
    p.session = auth::read64(rq->bytes + 88);
  } else
#endif
  if (!auth::parse(rq->bytes, rq->length, p)) { refuse(auth::MALFORMED); return; }
  if (!auth::equal(rq->bytes + 32, auth::signing_chain(genesis->id), 32)) { refuse(auth::WRONG_GENESIS); return; }
#if !TC_UNIFIED
  if (p.market != s->market.market) { refuse(auth::WRONG_MARKET); return; }
#endif
  if (p.account >= R) { refuse(auth::UNKNOWN_ACCOUNT); return; }
#if TC_MAKER_SLOTS
  const bool root = !auth::session_kind(p.kind);
#else
  const bool root = p.kind != auth::TRADE;
#endif
#if TC_CB_REFUSED_CONTROLS
  // A refused control (refused_control) is admitted here as a root-signed request on its account's root chain:
  // UNKNOWN_ACCOUNT or BAD_SIGNATURE below, else its nonce, below the cursor the chain starts from, is refused
  // there with the ring's answer (RETRY, NONCE_CONFLICT, ALREADY_EXECUTED), as apply_with would.
  if (control_kind(p.kind) &&
      !(a->control_at[i] && refused_control(s, genesis, rq, fact, scratch, &a->control_at[i]))) { a->key[i] = BARRIER; return; }
#else
  if (control_kind(p.kind)) { a->key[i] = BARRIER; return; }
#endif
  uint32_t session = S;
  bool inactive = false;
  if (root) {
    // apply_with's order: a keyless slot (one that opens on the chain) takes nothing root-signed but its OPEN.
    if (!auth::root_keyed(*s, p.account)) { refuse(auth::UNKNOWN_ACCOUNT); return; }
    const uint8_t* key = auth::root_key(*s, *genesis, p.account);  // apply_with's: CORRUPT_STATE when not the state's
    if (!key) { refuse(auth::CORRUPT_STATE); return; }
    // A paired root (an SLH-DSA half): its request opens a backup context in apply_with, in order (a barrier). So
    // does a request with an R commitment (auth_wire.cuh): apply_with refuses one of a Falcon-only root (MALFORMED).
    // So does every root-signed request while the market has a deprecated scheme (auth.cuh scheme_deprecated).
    if (auth::root_slh(*s, *genesis, p.account) || auth::r_committed(rq->bytes) || s->deprecated) {
      a->key[i] = BARRIER; return;
    }
    if (!fact_verify(*fact, true, key, rq, p, *scratch)) { refuse(auth::BAD_SIGNATURE); return; }
  } else {
    // A grant can reuse this slot between the opening fact and this window.
    // Rebind the hint to the current session before using its key or nonce.
    const uint32_t hint = fact->session;
    const bool appended = virtual_slot < S;
    if (appended) session = virtual_slot;
    else if (hint < S && hint < s->session_count &&
        s->sessions[hint].account == p.account && s->sessions[hint].id == p.session) session = hint;
    else session = fact_session(*s, p, &a->sessions);
    if (session == S) { refuse(auth::UNKNOWN_SESSION); return; }
    // A session of a deprecated scheme (auth.cuh scheme_deprecated: SCHEME_REFUSED before its signature): a barrier.
    if (!appended && auth::scheme_deprecated(*s, auth::session_falcon(s->sessions[session]) ? auth::SCHEME_FALCON
                                                                                                  : auth::SCHEME_ED25519)) {
      a->key[i] = BARRIER; return;
    }
    // Only an opening slot may read its session record here. A virtual Falcon verdict is bound below.
    const bool falcon = !appended && auth::session_falcon(s->sessions[session]);
    // A signature an Ed25519 session cannot have (not 64 bytes), or a slot of no scheme a grant writes: a barrier, so
    // apply_with decides it in order (BAD_SIGNATURE, CORRUPT_STATE).
    if (!appended && !falcon && (!auth::session_ed25519(s->sessions[session]) || p.signature_len != 64)) {
      a->key[i] = BARRIER; return;
    }
    inactive = !appended && !s->sessions[session].active;
    bool valid;
    if (virtual_falcon >= 0) {
      valid = virtual_falcon != 0;
    } else if (falcon) {
      // Its checked fact (profile 3, exec_facts) decides when it is of exactly these bytes, this slot and the key this
      // slot's session names now; otherwise a barrier: apply_with checks it in order, as before.
      if (!falcon_fact_decides(*s, session, *rq, *fact, valid)) { a->key[i] = BARRIER; return; }
    } else {
      if constexpr (PendingGrants) {
        // Every signature will be checked against this opening slot or the
        // proved table for this exact earlier grant before core can publish.
        const auto* signer = virtual_signer ? virtual_signer : s->sessions[session].key;
        valid = fact->session == (virtual_signer ? S : session) && fact->valid && fact_matches(*fact, false, signer, *rq);
      } else {
#if TC_CB_LAZY_KEY_TABLES
        const auto* table = virtual_signer ? fact->grant_table : auth::lazy_table_if_hot(session, s->sessions[session].key);
        const auto* signer = virtual_signer ? virtual_signer : s->sessions[session].key;
#else
        const auto* table = virtual_signer ? virtual_signer : &s->sessions[session].table;
        const auto* signer = virtual_signer ? virtual_signer->key : s->sessions[session].key;
#endif
        valid = fact_verify(*fact, false, signer, rq, p, *scratch, table);
      }
    }
    if (!valid) {
      refuse(auth::BAD_SIGNATURE); return;
    }
  }
#if TC_CREDIT
  // The credit owner's signed limit order while its market lends it: apply_with refuses it (CREDIT_OWNER, taking its
  // position and nonce), so it is a barrier here and never a deferred trade (docs/markets.md).
  // The line changes only at an import (itself a barrier), so the run's starting state decides it.
  if (p.kind == auth::TRADE && settle::credit_refuses(s->market, p.trade)) { a->key[i] = BARRIER; return; }
#endif
#ifdef TC_ADMIT_SLOW_HASH
  {
    // Diagnostics: the request hash as apply_with makes it (sha_update / sha_final).
    Sha256 h; const uint8_t domain[32] = "amoeba/tensor/request/v1";
    sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, rq->bytes, p.signed_len);
    uint8_t id[32]; sha_final(&h, id);
    for (unsigned k = 0; k < 32; ++k) a->id[i][k] = id[k];
  }
#else
#if defined(TC_PARSED_TRADE_ID) && TC_PARSED_TRADE_ID
  if (p.kind == auth::TRADE) parsed_trade_id(*rq, a->id[i]);
  else
#endif
    request_id(rq->bytes, p.signed_len, a->id[i]);
#endif
  a->trade[i] = p.trade; a->nonce[i] = p.nonce; a->session[i] = root ? 0 : p.session;
  a->kind[i] = p.kind; a->account[i] = p.account;
  a->flags[i] = (root ? 2u : 0u) | (inactive ? 1u : 0u);
  if (lookup_ring) a->ring[i] = ring_find(s,a,p.account,root ? 1u : 0u,p.session,p.nonce);
  a->key[i] = root ? S + p.account : session;
}

