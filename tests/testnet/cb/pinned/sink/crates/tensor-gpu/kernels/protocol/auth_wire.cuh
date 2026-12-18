#pragma once
#include "../tc.cuh"

namespace tc::auth {
// Prototype authentication format v1; the embedded trade is the existing market
// fixture, not a decision on collateral, product semantics or final transaction format.
constexpr uint32_t HEADER_BYTES = 104, MAX_BODY_BYTES = 64, MAX_SIGNATURE_BYTES = 713;
constexpr uint32_t MAX_REQUEST_BYTES = HEADER_BYTES + MAX_BODY_BYTES + 2 + MAX_SIGNATURE_BYTES;
#if TC_MAKER_SLOTS
// Maker slots: the three control requests (spec 2 section 7.1; slots::SLOT_ACTIVATE..
// SLOT_DISABLE are the same numbers), session-signed like a trade, 64-byte bodies.
enum Kind : uint32_t { GRANT = 1, REVOKE = 2, TRADE = 3, SLOT_ACTIVATE = 4, SLOT_GUARD = 5, SLOT_DISABLE = 6 };
TC_FN bool session_kind(uint32_t kind) { return kind >= TRADE && kind <= SLOT_DISABLE; }
#else
enum Kind : uint32_t { GRANT = 1, REVOKE = 2, TRADE = 3 };
#endif
#if TC_COLLATERAL
// Collateral: deposit and withdraw (tc.cuh OP_DEPOSIT, OP_WITHDRAW) ride a
// request of their own kind, signed by the account's root (never a session;
// collateral spec section 4.1), whose 64-byte body is the row, as a trade's is.
// 7 is the settlement layer's import, 8 the slot layer's placement point.
constexpr uint32_t CASH = 9;
#endif
// Accounts that open on the chain (docs/keys-and-identity.md). A Falcon-512 public key
// (897 bytes) and its signature do not fit one request (MAX_REQUEST_BYTES, one 1,200-byte fragment), so the key
// comes first in two KEY parts: unsigned (signature length 0), session 0, nonce = the part's index 0 or 1, body
// = sha256(key) || 449 key bytes (part 0: bytes 0..448; part 1: bytes 449..896 and one zero byte). Then OPEN:
// session 0, root nonce 0, body = sha256(key), signed by that key; the chain joins the parts, and installs the
// key into the header's account slot when the slot has none (auth.cuh apply_key). 104 + 481 + 2 = 587 bytes and
// at most 104 + 32 + 2 + 713 = 851 bytes (det512's largest signature): both fit MAX_REQUEST_BYTES.
constexpr uint32_t OPEN = 10, KEY = 11;
constexpr uint32_t KEY_HASH_BYTES = 32, KEY_PART_BYTES = 449, KEY_BODY_BYTES = KEY_HASH_BYTES + KEY_PART_BYTES;
static_assert(2 * KEY_PART_BYTES == 897 + 1 && HEADER_BYTES + KEY_BODY_BYTES + 2 <= MAX_REQUEST_BYTES &&
              HEADER_BYTES + KEY_HASH_BYTES + 2 + MAX_SIGNATURE_BYTES <= MAX_REQUEST_BYTES, "OPEN and KEY fit a request");
// Falcon sessions (docs/keys-and-identity.md; built 6 December 2026, not yet run on a card).
// GRANT_KEYED: root-signed exactly like GRANT (session = nonce, consecutive root nonces, the same slot rules and
// refusals), its 64-byte body the session's scheme and key: byte 0 the scheme id, bytes 1..31 zero (else the request
// is malformed), bytes 32..63 the Ed25519 key (SCHEME_ED25519) or sha256 of the 897-byte Falcon-512 key
// (SCHEME_FALCON), which arrives first in the two KEY parts as an OPEN's key does (header account = the granting
// account; auth.cuh apply_with joins them). GRANT (1) stays an Ed25519 grant. A session-signed request (a TRADE)
// carries a 64-byte signature for an Ed25519 session and a det512 one (2..713 bytes, its byte 1 zero) for a Falcon
// session: parse takes either length, and the length and the session's scheme are matched where the session is
// known (auth.cuh apply_with: BAD_SIGNATURE otherwise). A Falcon TRADE is at most 104 + 64 + 2 + 713 = 883 bytes.
constexpr uint32_t GRANT_KEYED = 15;
constexpr uint8_t SCHEME_ED25519 = 0x01, SCHEME_FALCON = 0x02;   // spec section 1; 0x00 is never a scheme
// The schemes a market can have deprecated (spec section 6; docs/keys-and-identity.md): bit 1 << id.
constexpr uint32_t DEPRECATED_SCHEMES = (1u << SCHEME_ED25519) | (1u << SCHEME_FALCON);
TC_FN bool grant_kind(uint32_t kind) { return kind == GRANT || kind == GRANT_KEYED; }
// Root pairs (docs/keys-and-identity.md). A root is a Falcon-512
// key and an SLH-DSA-SHA2-128s key (32 bytes; all zero: a Falcon-only root, as every root before 6 December).
// - OPEN_PAIR: OPEN for a pair: session 0, root nonce 0, body = sha256(Falcon key) || SLH key (not all zero), signed
//   by the Falcon key, whose KEY parts came first. OPEN (32-byte body) stays for a Falcon-only account.
// - ROOT_CHANGE: root-signed, body = sha256(new Falcon key) || new SLH key (all zero: Falcon-only from then on); the new
//   Falcon key comes first in KEY parts. The slot's root becomes the new pair; every session of the account is revoked.
// - SLH_PART: the backup signature of a paired root's request, in SLH_PIECES pieces (section 4): unsigned, header account
//   = the account, nonce = the root request's nonce, session = the piece's index; body = the root request's id (32)
//   then the piece (slh_piece_bytes(index) bytes). Its body length depends on its index (body_size_of).
// 13 and 14 are the worm's (worm.cuh), 12 the bridge deposit's (bridge_chain.cuh).
constexpr uint32_t SLH_PART = 16, ROOT_CHANGE = 17, OPEN_PAIR = 18;
constexpr uint32_t SLH_PIECES = 12, SLH_KEY_BYTES = 32;
TC_FN uint32_t slh_piece_bytes(uint64_t piece) {   // crypto::slh_dsa::piece_bytes
  return piece == 0 ? 736 : piece <= 6 ? 720 : piece == 7 ? 640 : 624;
}
constexpr uint32_t SLH_PART_MAX_BODY = 32 + 736;
// The largest header + body any request signs or names: an SLH_PART's (above KEY's 481).
constexpr uint32_t MAX_SIGNED_BYTES = HEADER_BYTES + SLH_PART_MAX_BODY;
static_assert(MAX_SIGNED_BYTES + 2 <= MAX_REQUEST_BYTES && HEADER_BYTES + 64 + 2 + MAX_SIGNATURE_BYTES <= MAX_REQUEST_BYTES,
              "SLH_PART, OPEN_PAIR and ROOT_CHANGE fit a request");
#if TC_WORM_VM
// Worm VM v2 (docs/worm.md, section 6; its wire contract, Slice 1):
// - WORM_UPLOAD_PART: unsigned, session 0's place holds the object (total length in the low 32 bits, type in the high:
//   1 registration image, 2 replacement weights), nonce = the part's index, body = the next part's request id (zero at
//   the end) then 736 payload bytes. 104 + 768 + 2 = 874 bytes.
// - WORM_REGISTER: root-signed, session 0, body = image head id, sub-account (LE u32), 28 zero bytes.
// - WORM_CONTROL: body byte 0 the operation, byte 1 the authority (0 the owner's hot session: PAUSE only; 1 its root,
//   session 0), bytes 2..7 zero, 8..15 the worm id; the operation's argument and zero padding after. Ops 5..7 (the
//   owner's ALLOCATE, DEALLOCATE, FUNDS_OUT) name no worm (worm id 0); op 8 (RETIRE) names its worm.
// - WORM_TICK (Slice 2): a row the leader places, unsigned, account 0, session 0, a 64-byte body: its first 8 bytes the
//   leader-stamped time (LE u64 milliseconds; validators only require it never to go back: it ends stake epochs), the
//   rest zero; the nonce the leader's tick number (it makes every TICK's request id unique). One logical tick of the
//   market, whose surviving fresh orders rest inside the TICK's own event (worm/worm_vm_auth.cuh).
// WORM_FUND (23; docs/worm.md): bridged AMBA into an owner's worm-stake funds, in kind 12's
//   form (bridge_chain.cuh) and taken before any parse as kind 12 is (worm/worm_vm_fund.cuh); never parsed here.
#ifdef TC_ORDERING_WIRE
constexpr uint32_t WORM_UPLOAD_PART = 19, WORM_REGISTER = 20, WORM_CONTROL = 21, WORM_TICK = 22;
constexpr uint32_t WORM_FUND = 23;
#else
constexpr uint32_t WORM_UPLOAD_PART = 19, WORM_REGISTER = 20, WORM_CONTROL = 21, WORM_TICK = 22, WORM_FUND = 23;
#endif
constexpr uint32_t WORM_PART_BODY = 32 + 736;
static_assert(HEADER_BYTES + WORM_PART_BODY == MAX_SIGNED_BYTES && HEADER_BYTES + WORM_PART_BODY + 2 <= MAX_REQUEST_BYTES,
              "an upload part fits a request");
TC_FN bool worm_vm_kind(uint32_t kind) { return kind >= WORM_UPLOAD_PART && kind <= WORM_TICK; }
TC_FN bool worm_vm_row(uint32_t kind) { return kind == WORM_TICK; }   // the leader's alone
TC_FN bool unsigned_kind(uint32_t kind) {
  return kind == KEY || kind == SLH_PART || kind == WORM_UPLOAD_PART || kind == WORM_TICK;
}
#else
TC_FN bool unsigned_kind(uint32_t kind) { return kind == KEY || kind == SLH_PART; }
#endif
// The chain a request signs (docs/runtime.md): term 1's genesis id
// of the market chain, in the 32-byte genesis field (bytes 32..63) of every term's requests, so a session
// granted once keeps signing in every later term. A term's own genesis id still names the term everywhere
// else (votes, anchors, roots). A term that opens on a carried state names its chain (chain_name, once,
// before any request); a term that names none is its chain's first, and its own genesis id is the chain id.
// Replays across terms are stopped by the carried root cursors and session nonce windows, not by this field.
__device__ uint8_t chain_named_id[32];
__device__ uint32_t chain_named;
TC_FN const uint8_t* signing_chain(const uint8_t* genesis) { return chain_named ? chain_named_id : genesis; }
TC_FN void chain_name(const uint8_t* chain) {
  uint8_t any = 0;
  for (unsigned i = 0; i < 32; ++i) { chain_named_id[i] = chain[i]; any |= chain[i]; }
  chain_named = any != 0;
}
struct Request { uint8_t bytes[MAX_REQUEST_BYTES]; uint32_t length; };
struct Parsed {
  Kind kind;
  uint32_t market, account, body_len, signed_len, signature_len;
  uint64_t nonce, session;
  const uint8_t *body, *signature;
  TxVector trade;
};
TC_FN uint32_t read32(const uint8_t* p) {
  uint32_t v = 0; for (unsigned i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8*i); return v;
}
TC_FN uint64_t read64(const uint8_t* p) {
  uint64_t v = 0; for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8*i); return v;
}
TC_FN void write32(uint8_t* p, uint32_t v) { for (unsigned i = 0; i < 4; ++i) p[i] = v >> (8*i); }
TC_FN void write64(uint8_t* p, uint64_t v) { for (unsigned i = 0; i < 8; ++i) p[i] = v >> (8*i); }
TC_FN bool equal(const uint8_t* a, const uint8_t* b, uint32_t n) {
  uint8_t difference = 0; for (uint32_t i = 0; i < n; ++i) difference |= a[i] ^ b[i]; return difference == 0;
}
// The R commitment (docs/keys-and-identity.md). A paired root's request carries in the header's
// two reserved words, bytes 76..79 then 100..103, the first 8 bytes of sha256("amoeba-l1/slh-r/v1" || R): the domain's
// 18 ASCII bytes (no padding, no NUL), R the first 16 bytes of its backup signature (SLH_PART piece 0). The Falcon
// signature covers the header, so the R a backup context takes is bound to the root's request: piece 0's own check
// authenticates only the 9 bits of R's indices that pick layer 6's leaf (crypto/slh_dsa.cuh), and a piece 0 with a
// ground R would otherwise be accepted and every honest piece after it refused. Only the root-signed kinds may carry it
// (r_commit_kind); every other request keeps both words zero (parse), and so does a Falcon-only root's (auth.cuh
// apply_with: MALFORMED), whose requests are byte for byte what they were before.
constexpr uint32_t R_COMMIT_BYTES = 8, SLH_R_BYTES = 16;
TC_CONST uint8_t SLH_R_DOMAIN[18] = {'a','m','o','e','b','a','-','l','1','/','s','l','h','-','r','/','v','1'};
TC_FN bool r_commit_kind(uint32_t kind) {
#if TC_COLLATERAL
  if (kind == CASH) return true;
#endif
#if TC_WORM_VM
  if (kind == WORM_REGISTER) return true;   // a WORM_CONTROL's depends on its authority byte (parse)
#endif
  return kind == GRANT || kind == REVOKE || kind == GRANT_KEYED || kind == ROOT_CHANGE;
}
TC_FN bool r_committed(const uint8_t* header) { return read32(header + 76) || read32(header + 100); }
TC_FN void r_commitment(const uint8_t* header, uint8_t out[R_COMMIT_BYTES]) {
  for (uint32_t i = 0; i < 4; ++i) { out[i] = header[76 + i]; out[4 + i] = header[100 + i]; }
}
// The commitment to R (what a paired root's request carries, and what SLH_PART piece 0's R must give).
TC_FN void r_commitment_of(const uint8_t R[SLH_R_BYTES], uint8_t out[R_COMMIT_BYTES]) {
  Sha256 h; uint8_t digest[32];
  sha_init(&h); sha_update(&h, SLH_R_DOMAIN, sizeof(SLH_R_DOMAIN)); sha_update(&h, R, SLH_R_BYTES); sha_final(&h, digest);
  for (uint32_t i = 0; i < R_COMMIT_BYTES; ++i) out[i] = digest[i];
}
TC_FN uint32_t body_size(Kind kind) {
  // 64 for the rest: TRADE, CASH, GRANT_KEYED (scheme byte, 31 zeros, key or key hash), OPEN_PAIR, ROOT_CHANGE and the
  // slot requests. SLH_PART's depends on its piece: body_size_of.
  return kind == GRANT || kind == OPEN ? 32 : kind == REVOKE ? 0 : kind == KEY ? KEY_BODY_BYTES : 64;
}
// A request's body length from its kind and session (an SLH_PART's piece index; 0 for an index past the last piece).
TC_FN uint32_t body_size_of(uint32_t kind, uint64_t session) {
  if (kind == SLH_PART) return session < SLH_PIECES ? 32 + slh_piece_bytes(session) : 0;
#if TC_WORM_VM
  if (kind == WORM_UPLOAD_PART) return WORM_PART_BODY;
#endif
  return body_size(Kind(kind));
}
TC_FN void begin(Request& r, const uint8_t genesis[32], Kind kind, uint32_t market,
                 uint32_t account, uint64_t nonce, uint64_t session) {
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  for (unsigned i = 0; i < HEADER_BYTES; ++i) r.bytes[i] = 0;
  for (unsigned i = 0; i < 32; ++i) { r.bytes[i] = domain[i]; r.bytes[32+i] = genesis[i]; }
  write32(r.bytes+64, kind); write32(r.bytes+68, market); write32(r.bytes+72, account);
  write64(r.bytes+80, nonce); write64(r.bytes+88, session); write32(r.bytes+96, body_size_of(kind, session));
  r.length = HEADER_BYTES + body_size_of(kind, session);
}
TC_FN bool finish(Request& r, const uint8_t* signature, uint32_t length) {
  if (length > MAX_SIGNATURE_BYTES || r.length > MAX_SIGNED_BYTES ||
      r.length + 2 + length > MAX_REQUEST_BYTES) return false;
  auto offset = r.length;
  r.bytes[offset] = length; r.bytes[offset+1] = length >> 8;
  for (unsigned i = 0; i < length; ++i) r.bytes[offset+2+i] = signature[i];
  r.length += 2 + length;
  return true;
}
TC_FN void trade_bytes(uint8_t* out, const TxVector& tx) {
  out[0] = tx.version; out[1] = tx.op; out[2] = tx.side; out[3] = tx.flags;
  write32(out+4, tx.market); write32(out+8, tx.account); write32(out+12, tx.price);
  write32(out+16, tx.qty); write32(out+20, tx.pad); write64(out+24, tx.nonce); write64(out+32, tx.target);
  for (unsigned i = 0; i < 3; ++i) write64(out+40+i*8, tx.reserved[i]);
}
#if TC_MARKET_TRANSFER
TC_FN bool transfer_request(const uint8_t* bytes, uint32_t length) {
  const uint8_t domain[32] = "amoeba/xfer/request/v1";
  return length >= 68 && read32(bytes+64) == 13 && equal(bytes,domain,32);
}
TC_FN bool transfer_barrier(const uint8_t* bytes, uint32_t length) {
  if (length < 68) return false;
  const uint32_t kind = read32(bytes+64);
  return kind == SLH_PART || (kind == CASH && length >= HEADER_BYTES+2 &&
         (bytes[HEADER_BYTES+1] == OP_TRANSFER_OUT || bytes[HEADER_BYTES+1] == OP_WITHDRAW)) ||
         transfer_request(bytes,length);
}
#endif
TC_FN bool parse(const uint8_t* bytes, uint32_t length, Parsed& p) {
  if (length < HEADER_BYTES + 2 || length > MAX_REQUEST_BYTES) return false;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  if (!equal(bytes, domain, 32)) return false;
  auto kind = read32(bytes+64);
#if TC_WORM_VM
  // A root WORM_CONTROL (authority byte 1) may carry the R commitment too; its body is bounds-checked first.
  if (r_committed(bytes) && !r_commit_kind(kind) &&
      !(kind == WORM_CONTROL && length >= HEADER_BYTES + 64 + 2 && bytes[HEADER_BYTES + 1] == 1)) return false;
  if (worm_vm_kind(kind)) {} else
#else
  if (r_committed(bytes) && !r_commit_kind(kind)) return false;   // the R commitment's words: root-signed kinds only
#endif
#if TC_MAKER_SLOTS && TC_COLLATERAL
  if ((kind < GRANT || kind > SLOT_DISABLE) && kind != CASH && kind != OPEN && kind != KEY && kind != GRANT_KEYED &&
      kind != SLH_PART && kind != ROOT_CHANGE && kind != OPEN_PAIR) return false;
#elif TC_COLLATERAL
  if ((kind < GRANT || kind > TRADE) && kind != CASH && kind != OPEN && kind != KEY && kind != GRANT_KEYED &&
      kind != SLH_PART && kind != ROOT_CHANGE && kind != OPEN_PAIR) return false;
#elif TC_MAKER_SLOTS
  if ((kind < GRANT || kind > SLOT_DISABLE) && kind != OPEN && kind != KEY && kind != GRANT_KEYED &&
      kind != SLH_PART && kind != ROOT_CHANGE && kind != OPEN_PAIR) return false;
#else
  if ((kind < GRANT || kind > TRADE) && kind != OPEN && kind != KEY && kind != GRANT_KEYED &&
      kind != SLH_PART && kind != ROOT_CHANGE && kind != OPEN_PAIR) return false;
#endif
  p.kind = Kind(kind); p.market = read32(bytes+68); p.account = read32(bytes+72);
  p.nonce = read64(bytes+80); p.session = read64(bytes+88); p.body_len = read32(bytes+96);
  if (!p.body_len && p.kind == SLH_PART) return false;   // a piece index past the last
  if (p.body_len != body_size_of(p.kind, p.session) || (grant_kind(p.kind) && p.session != p.nonce)) return false;
  if (((p.kind == OPEN || p.kind == OPEN_PAIR) && (p.session || p.nonce)) || (p.kind == KEY && (p.session || p.nonce > 1)))
    return false;
  p.signed_len = HEADER_BYTES + p.body_len;
  if (length < p.signed_len + 2) return false;
  p.signature_len = uint32_t(bytes[p.signed_len]) | (uint32_t(bytes[p.signed_len+1]) << 8);
  if (p.signature_len > MAX_SIGNATURE_BYTES || length != p.signed_len + 2 + p.signature_len) return false;
  // A TRADE's signature is its session's: 64 bytes (Ed25519) or det512's 2..713 (Falcon). Which one the session
  // needs is checked where the session is known (auth.cuh apply_with), so every fast path that takes only Ed25519
  // checks signature_len == 64 itself. The slot requests stay Ed25519-only (spec section 2: "when built").
  // KEY and SLH_PART are unsigned (signature length 0); every other kind is signed.
#if TC_MAKER_SLOTS
  if ((session_kind(p.kind) && p.kind != TRADE && p.signature_len != 64) || (unsigned_kind(p.kind) && p.signature_len) ||
      (!unsigned_kind(p.kind) && p.signature_len < 2)) return false;
#else
  if ((unsigned_kind(p.kind) && p.signature_len) || (!unsigned_kind(p.kind) && p.signature_len < 2)) return false;
#endif
  p.body = bytes + HEADER_BYTES; p.signature = bytes + p.signed_len + 2;
  // GRANT_KEYED: bytes 1..31 of the body are zero (the scheme byte is checked by apply_with: SCHEME_REFUSED).
  if (p.kind == GRANT_KEYED) {
    uint8_t any = 0;
    for (uint32_t i = 1; i < 32; ++i) any |= p.body[i];
    if (any) return false;
  }
  // Part 1 holds key bytes 449..896 and a zero: anything else there is no key's part.
  if (p.kind == KEY && p.nonce == 1 && p.body[KEY_BODY_BYTES - 1]) return false;
#if TC_WORM_VM
  // v2 sessions: a part's names its object (checked in full where it is staged: coreb::upload); REGISTER and a root
  // CONTROL sign with the root (session 0), a hot CONTROL names its session; a TICK carries account 0, session 0 and a
  // zero body after its time. Body forms are checked here, before any state is read.
  if (p.kind == WORM_REGISTER) {
    uint8_t any = 0;
    for (uint32_t i = 36; i < 64; ++i) any |= p.body[i];
    if (any || p.session) return false;
  }
  if (p.kind == WORM_CONTROL) {
    const uint8_t op = p.body[0], authority = p.body[1];
    uint8_t any = 0;
    for (uint32_t i = 2; i < 8; ++i) any |= p.body[i];
    // Ops 5..7 are the owner's (docs/worm.md: ALLOCATE an owner u32, DEALLOCATE nothing,
    // FUNDS_OUT amount u64 above 0, after u64, destination 32), worm id 0 (coreb wire.cuh parse_control); op 8 RETIRE
    // is a worm's, no argument.
    const uint32_t used = op == 2 ? 32 : op == 3 ? 10 : op == 4 ? 9 : op == 5 ? 4 : op == 7 ? 48 : 0;
    for (uint32_t i = 16 + used; i < 64; ++i) any |= p.body[i];
    uint8_t worm = 0, amount = 0;
    for (uint32_t i = 8; i < 16; ++i) worm |= p.body[i];
    for (uint32_t i = 16; i < 24; ++i) amount |= p.body[i];
    if (any || op > 8 || authority > 1 || (op == 4 && p.body[24] > 1) || (op >= 5 && op <= 7 && worm) ||
        (op == 7 && !amount))
      return false;
    if (authority == 0 && (op != 0 || !p.session || r_committed(bytes))) return false;   // hot: PAUSE only
    if (authority == 1 && p.session) return false;
  }
  if (worm_vm_row(p.kind)) {
    uint8_t any = 0;
    for (uint32_t i = 8; i < 64; ++i) any |= p.body[i];
    if (any || p.account || p.session) return false;
  }
#endif
#if TC_COLLATERAL
  if (p.kind == TRADE || p.kind == CASH) {
#else
  if (p.kind == TRADE) {
#endif
    const auto b = p.body;
#if TC_MARKET_TRANSFER
    if (p.kind == CASH && b[1] == OP_TRANSFER_OUT) {
      // Body 56..64: the open tag (the shared-USDC spec, section 10): 0, or funding_tag of a key's hash.
      if (p.session || b[0] || b[2] || b[3] || read32(b+12) || (read64(b+56) && (read64(b+56) & 7) != 1)) return false;
      p.trade = {}; p.trade.op = OP_TRANSFER_OUT; p.trade.market = p.market; p.trade.account = p.account;
      p.trade.nonce = p.nonce; p.trade.target = read64(b+4); p.trade.reserved[0] = read64(b+48);
      p.trade.reserved[1] = read64(b+56);
      return true;  // p.body+16 retains the entire signed destination chain
    }
#endif
    p.trade = {};
    p.trade.version = b[0]; p.trade.op = b[1]; p.trade.side = b[2]; p.trade.flags = b[3];
    p.trade.market = read32(b+4); p.trade.account = read32(b+8); p.trade.price = read32(b+12);
    p.trade.qty = read32(b+16); p.trade.pad = read32(b+20);
    p.trade.nonce = read64(b+24); p.trade.target = read64(b+32);
    for (unsigned i = 0; i < 3; ++i) p.trade.reserved[i] = read64(b+40+i*8);
#if TC_COLLATERAL
    // A trade carries a limit or a cancel; a cash request a deposit or a withdraw,
    // its amount in reserved[0] (tc::validate checks the rest of its form). A withdraw's
    // reserved[1..2] are its destination commitment, the first 16 bytes of
    // sha256("amoeba/withdraw-destination/v1" || the 32-byte destination) (zero: none),
    // inside the root-signed bytes; the chain keeps nothing else of it
    // Every other body has them zero.
    const bool cash = p.kind == CASH;
    const bool destination = cash && p.trade.op == OP_WITHDRAW;
#if TC_UNIFIED
    // The unified engine's cash ops (contract 3): 8 DEPOSIT, 9 WITHDRAW, 11 ORACLE_IN and 14 MOVE, the asset in `side`;
    // a MOVE's reserved[1] is its open tag (its reserved[2] and the rest of its form are the engine's, contract 3.1).
    const bool move = cash && p.trade.op == uni::OP_MOVE;
#if TC_UNIFIED_WORM_VM
    // With the engine's worm (docs/worm.md 6.8): 15 STAKE and 16 UNSTAKE too, a cash request's
    // form (the engine's do_stake checks the rest: AMBA only, the amount in reserved[0]).
    const bool stake = cash && (p.trade.op == uni::OP_WORM_STAKE || p.trade.op == uni::OP_WORM_UNSTAKE);
    if (p.trade.version != VERSION || p.trade.flags || p.trade.pad ||
        (!cash && p.trade.reserved[0]) || (!destination && !move && (p.trade.reserved[1] || p.trade.reserved[2])) ||
        (!cash && p.trade.op != OP_LIMIT && p.trade.op != OP_CANCEL) ||
        (cash && p.trade.op != OP_DEPOSIT && p.trade.op != OP_WITHDRAW && p.trade.op != uni::OP_ORACLE_IN && !move &&
         !stake) ||
        p.trade.market != p.market || p.trade.account != p.account || p.trade.nonce != p.nonce) return false;
#else
    if (p.trade.version != VERSION || p.trade.flags || p.trade.pad ||
        (!cash && p.trade.reserved[0]) || (!destination && !move && (p.trade.reserved[1] || p.trade.reserved[2])) ||
        (!cash && p.trade.op != OP_LIMIT && p.trade.op != OP_CANCEL) ||
        (cash && p.trade.op != OP_DEPOSIT && p.trade.op != OP_WITHDRAW && p.trade.op != uni::OP_ORACLE_IN && !move) ||
        p.trade.market != p.market || p.trade.account != p.account || p.trade.nonce != p.nonce) return false;
#endif
#else
#if TC_RANGES
    // Capped ranges (docs/markets.md, "Capped ranges"): a limit carries its range in pad
    // (lo | (T - hi) << 16, zero: [0, T]). Parse takes any value there, so a bad range becomes an ordered
    // BAD_RANGE outcome (tc::validate) instead of a MALFORMED drop; a cancel and a cash request keep pad zero.
    if (p.trade.version != VERSION || p.trade.flags || (p.trade.pad && (cash || p.trade.op != OP_LIMIT)) ||
#else
    if (p.trade.version != VERSION || p.trade.flags || p.trade.pad ||
#endif
        (!cash && p.trade.reserved[0]) || (!destination && (p.trade.reserved[1] || p.trade.reserved[2])) ||
        (!cash && p.trade.op != OP_LIMIT && p.trade.op != OP_CANCEL) ||
        (cash && p.trade.op != OP_DEPOSIT && p.trade.op != OP_WITHDRAW
#if TC_ORACLE_CASH
         && p.trade.op != OP_ORACLE_IN  // collateral into the oracle (docs/oracle.md)
#endif
        ) ||
        p.trade.market != p.market || p.trade.account != p.account || p.trade.nonce != p.nonce) return false;
#endif
#else
#if TC_RANGES
    // The ordering cubin builds without collateral but must order a ranged limit like the sink parses it (any pad
    // on OP_LIMIT, zero on a cancel), or it would drop it as MALFORMED before the sink could refuse or execute it.
    if (p.trade.version != VERSION || p.trade.flags || (p.trade.pad && p.trade.op != OP_LIMIT) ||
#else
    if (p.trade.version != VERSION || p.trade.flags || p.trade.pad ||
#endif
        p.trade.reserved[0] || p.trade.reserved[1] || p.trade.reserved[2] ||
        (p.trade.op != OP_LIMIT && p.trade.op != OP_CANCEL) ||
        p.trade.market != p.market || p.trade.account != p.account || p.trade.nonce != p.nonce) return false;
#endif
  }
  return true;
}
} // namespace tc::auth
