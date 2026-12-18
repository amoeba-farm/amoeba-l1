// Deposits by the validators' observation (docs/bridge.md,
// "Deposits (Solana to L1)", kind 12). Included by auth.cuh between its namespace
// blocks, after chain_auth.cuh and before apply_with, which hands every kind-12 request here.
//
// A deposit carries its own proof: a quorum of the term's validators' hot-key signatures, each over what that
// validator read from Solana for the account (the Ledger's `deposited`, a monotone total). The chain credits
// `total - received` (tc.cuh do_cash, op OP_BRIDGE_IN), so a repeated or late certificate credits nothing
// twice; one whose total is not above the account's received is ALREADY_EXECUTED (no position).
//
// The request (unsigned by any account; no nonce orders it, the monotone total does):
//   header (104): "amoeba/tensor/auth/v1", the genesis field (as every request: what apply_with checks),
//                 kind 12, market, account, 0, nonce 0, session 0, body length 64, 0
//   body (64):    total (u64 LE), the key hash (32; all zero but in an opening deposit), then 24 zero bytes
//   signature:    u16 length, then 3..N entries of 73 bytes, signers strictly increasing:
//                 signer (u8), observed (u64 LE, >= total), Ed25519 signature (64) by the signer's hot key over
//                 "amoeba/bridge/deposit/v1" (zero-padded to 32) || genesis field (32) || market (u32 LE)
//                 || account (u32 LE) || observed (u64 LE)                                          (80 bytes)
//                 or, for an opening deposit, over
//                 "amoeba/bridge/deposit-key/v1" (zero-padded to 32) || genesis field (32) || market (u32 LE)
//                 || account (u32 LE) || observed (u64 LE) || key hash (32)                        (112 bytes)
// An OPENING DEPOSIT (docs/bridge.md, "Opening deposits"; 8 December 2026: a small deposit
// is required to open an account slot) funds a keyless slot for the Falcon key whose hash its body names: each
// signer observed the Solana ledger of that key's recipient (the sink takes the key from the slot's pending KEY
// parts) and signed the hash with the total, so the certificate names the key as well as the slot. Applied, it
// credits the slot as any deposit and binds it to the key (auth.cuh open_funded: Cursor.revoked of a keyless slot);
// the key's OPEN (or OPEN_PAIR) then installs it. Refused ACCOUNT_TAKEN when the slot has a key, or is bound to
// another key; a deposit naming no key (all zero) is the keyed slots' form, as before.
// Each signer's key is its genesis hot key with the receipts purpose (hot_key.cuh hot_permits admits the
// domain), so the quorum is a function of the genesis alone and every validator checks the same rule.
// The request's id (its receipt) covers the header and body, not the signatures: two certificates of the
// same total are one deposit.
#pragma once

namespace tc::bridge_chain {
#if TC_MARKET_TRANSFER
constexpr uint32_t TRANSFER_KIND = 13;
// The inbound observation (200 bytes; the shared-USDC spec, opening a slot by transfer): ..., the fact's hash at 160, then
// the fact's open tag at 192 (0: none), which the IN request carries at 160 (its body's last word).
__device__ inline void observation(uint8_t* m,const uint8_t* dest,const uint8_t* source,const uint8_t* term,
                                   uint32_t dm,uint32_t sm,uint32_t a,uint64_t seq,uint64_t amount,const uint8_t* hash,
                                   uint64_t open_tag) {
  const char domain[32]="amoeba/xfer/in/v1";
  __builtin_memcpy(m,domain,32); __builtin_memcpy(m+32,dest,32); __builtin_memcpy(m+64,source,32);
  __builtin_memcpy(m+96,term,32); xfer::put(m+128,dm,4); xfer::put(m+132,sm,4); xfer::put(m+136,a,4);
  xfer::put(m+140,0,4); xfer::put(m+144,seq,8); xfer::put(m+152,amount,8); __builtin_memcpy(m+160,hash,32);
  xfer::put(m+192,open_tag,8);
}
#endif
constexpr uint32_t DEPOSIT_KIND = 12;           // OPEN 10, KEY 11, this 12
constexpr uint32_t ENTRY_BYTES = 1 + 8 + 64, MESSAGE_BYTES = 80, QUORUM = 3, MAX_SIGNERS = 8;
constexpr uint32_t KEY_MESSAGE_BYTES = MESSAGE_BYTES + 32;   // an opening deposit's: the key hash after the total
#define TC_BRIDGE_DEPOSIT_DOMAIN "amoeba/bridge/deposit/v1"
#define TC_BRIDGE_DEPOSIT_KEY_DOMAIN "amoeba/bridge/deposit-key/v1"
#define TC_BRIDGE_RECIPIENT_DOMAIN "amoeba/bridge/recipient/v2"
#define TC_BRIDGE_RELEASE_DOMAIN "amoeba/bridge/release/v1"
// The genesis hot keys (copied from the committee by tc_live_sink_init: load_hot, below) and their purposes.
__device__ uint8_t hot[MAX_SIGNERS][32];
__device__ uint64_t hot_purposes[MAX_SIGNERS];
__device__ uint32_t hot_count;
__device__ unsigned long long counts[8];        // applied, refused quorum, refused form, already credited
template<typename C> __device__ inline void load_hot(const C& committee, uint32_t n) {
  hot_count = 0;
  if (n > MAX_SIGNERS) return;
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t b = 0; b < 32; ++b) hot[i][b] = committee.hot[i][b];
    hot_purposes[i] = committee.hot_purposes[i];
  }
  hot_count = n;
}
__device__ inline uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
__device__ inline uint64_t rd64(const uint8_t* p) { return uint64_t(rd32(p)) | uint64_t(rd32(p + 4)) << 32; }
__device__ inline void wr32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
__device__ inline void wr64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
__device__ inline bool same(const uint8_t* a, const uint8_t* b, uint32_t n) {
  uint8_t d = 0; for (uint32_t i = 0; i < n; ++i) d |= a[i] ^ b[i]; return d == 0;
}
// The bytes a signer signs (80): see the header.
__device__ inline void deposit_message(uint8_t* m, const uint8_t genesis_field[32], uint32_t market, uint32_t account,
                                       uint64_t observed) {
  const uint8_t domain[32] = TC_BRIDGE_DEPOSIT_DOMAIN;
  for (int i = 0; i < 32; ++i) { m[i] = domain[i]; m[32 + i] = genesis_field[i]; }
  wr32(m + 64, market); wr32(m + 68, account); wr64(m + 72, observed);
}
// An opening deposit's (112): the same fields under its own domain, then the hash of the key it opens the slot for.
__device__ inline void deposit_key_message(uint8_t* m, const uint8_t genesis_field[32], uint32_t market,
                                           uint32_t account, uint64_t observed, const uint8_t key_hash[32]) {
  const uint8_t domain[32] = TC_BRIDGE_DEPOSIT_KEY_DOMAIN;
  for (int i = 0; i < 32; ++i) { m[i] = domain[i]; m[32 + i] = genesis_field[i]; m[80 + i] = key_hash[i]; }
  wr32(m + 64, market); wr32(m + 68, account); wr64(m + 72, observed);
}
// Whether a kind-12 body names a key (an opening deposit): its bytes 8..40.
__device__ inline bool names_key(const uint8_t* body) {
  uint8_t any = 0; for (int i = 8; i < 40; ++i) any |= body[i]; return any != 0;
}
// Whether `bytes` is a kind-12 request (its form is checked by apply_bridge_deposit).
__device__ inline bool is_deposit(const uint8_t* bytes, uint32_t length) {
  return length >= 104 && rd32(bytes + 64) == DEPOSIT_KIND;
}
#if TC_WORM_VM || TC_SPOT || TC_UNIFIED
// (A spot market (TC_SPOT) takes the same form as its base side's deposit: apply_bridge_deposit below; the unified
// engine (TC_UNIFIED) its rows' amba.)
// Bridged AMBA into an owner's worm-stake funds (docs/worm.md): kind 12's form under kind 23,
// its signers' figure an AMBA ledger's deposited - staked, signed under its own domain (the AMBA mint is the config's
// fourth 32 bytes: bridge board CONFIG_BYTES). Applied by worm/worm_vm_fund.cuh.
constexpr uint32_t FUND_KIND = 23;
#define TC_BRIDGE_DEPOSIT_AMBA_DOMAIN "amoeba/bridge/deposit-amba/v1"
__device__ inline void deposit_amba_message(uint8_t* m, const uint8_t genesis_field[32], uint32_t market,
                                            uint32_t account, uint64_t figure) {
  const uint8_t domain[32] = TC_BRIDGE_DEPOSIT_AMBA_DOMAIN;
  for (int i = 0; i < 32; ++i) { m[i] = domain[i]; m[32 + i] = genesis_field[i]; }
  wr32(m + 64, market); wr32(m + 68, account); wr64(m + 72, figure);
}
__device__ inline bool is_fund(const uint8_t* bytes, uint32_t length) {
  return length >= 104 && rd32(bytes + 64) == FUND_KIND;
}
#endif
#if TC_SPOT || TC_UNIFIED
// A spot market's AMBA opening deposit (docs/markets.md): kind 23 naming a key,
// each signer's figure over "amoeba/bridge/open-amba/v1" (zero-padded to 32) || genesis field (32) || market (u32 LE)
// || account (u32 LE) || figure (u64 LE) || key hash (32): 112 bytes, as kind 12's opening observation
// (bridge_validators.py deposit_amba_message with the key hash).
#define TC_BRIDGE_OPEN_AMBA_DOMAIN "amoeba/bridge/open-amba/v1"
__device__ inline void open_amba_message(uint8_t* m, const uint8_t genesis_field[32], uint32_t market, uint32_t account,
                                         uint64_t figure, const uint8_t key_hash[32]) {
  const uint8_t domain[32] = TC_BRIDGE_OPEN_AMBA_DOMAIN;
  for (int i = 0; i < 32; ++i) { m[i] = domain[i]; m[32 + i] = genesis_field[i]; m[80 + i] = key_hash[i]; }
  wr32(m + 64, market); wr32(m + 68, account); wr64(m + 72, figure);
}
#endif
} // namespace tc::bridge_chain

namespace tc::auth {
#if TC_COLLATERAL && TC_FORMAT_B
// The admission of a kind-12 request. Refused before any change: MALFORMED (form), WRONG_GENESIS,
// WRONG_MARKET, UNKNOWN_ACCOUNT, BAD_SIGNATURE (fewer than QUORUM granted signers whose signature verifies
// over an observed total at or above the request's), ACCOUNT_TAKEN (an opening deposit for a slot that has a key
// or is bound to another key), ALREADY_EXECUTED (the total is not above received).
// Applied: one stream position, the market's own do_cash credit (its outcome, e.g. COLLATERAL_SHORT, as for
// any request), the receipt (root 2: no retry ever matches it) and the result of kind 12.
// Its refusals, in apply_bridge_deposit's order, on a state (no change, no count): MALFORMED, WRONG_GENESIS,
// WRONG_MARKET, UNKNOWN_ACCOUNT, CORRUPT_STATE, BAD_SIGNATURE, ACCOUNT_TAKEN (an opening deposit only),
// ALREADY_EXECUTED; APPLIED when none applies. Each depends on the request and the genesis alone, but
// ALREADY_EXECUTED on the account's received, which only a deposit that applies raises, and an opening deposit's
// ACCOUNT_TAKEN on the slot's key (an OPEN gives it one, for good) and its funding tag (only a deposit that applies
// sets it; the OPEN that clears it gives the slot its key): so a refusal holds on every state that extends `s` up to
// the next applied deposit
// (the walk and the admission take a refused deposit inside a run, coordinator's review M1, 30 November: junk of
// kind 12 split every run before).
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission deposit_refusal(const State<R,S,H>& s, const Genesis<R>& genesis,
                                                         const uint8_t* bytes, uint32_t length, Scratch& scratch,
                                                         uint32_t* form = nullptr) {
  namespace bc = tc::bridge_chain;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  constexpr uint32_t SIGNED = HEADER_BYTES + 64;
  if (form) *form = 1;
#if TC_SPOT || TC_UNIFIED
  // The spot market: kind 12 (USDC observed) credits the quote, kind 23 (AMBA observed, worm/worm_vm_fund.cuh's form:
  // its figure signed under "amoeba/bridge/deposit-amba/v1", no key named) the base. The unified engine: the row's
  // usdc and amba (contract 14.8).
  const bool amba = length >= 68 && bc::rd32(bytes + 64) == bc::FUND_KIND;
  if (length < SIGNED + 2 || !bc::same(bytes, domain, 32) || (bc::rd32(bytes + 64) != bc::DEPOSIT_KIND && !amba) ||
#else
  if (length < SIGNED + 2 || !bc::same(bytes, domain, 32) || bc::rd32(bytes + 64) != bc::DEPOSIT_KIND ||
#endif
      bc::rd32(bytes + 76) || bc::rd64(bytes + 80) || bc::rd64(bytes + 88) || bc::rd32(bytes + 96) != 64 ||
      bc::rd32(bytes + 100)) return MALFORMED;
  const uint8_t* body = bytes + HEADER_BYTES;
  for (uint32_t i = 40; i < 64; ++i) if (body[i]) return MALFORMED;
  const uint32_t signature_length = uint32_t(bytes[SIGNED]) | uint32_t(bytes[SIGNED + 1]) << 8;
  const uint32_t entries = signature_length / bc::ENTRY_BYTES;
  if (length != SIGNED + 2 + signature_length || signature_length % bc::ENTRY_BYTES || entries < bc::QUORUM ||
      entries > bc::hot_count) return MALFORMED;
  if (form) *form = 0;
  if (!equal(bytes + 32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;  // the chain id (decision 1)
  const uint32_t market = bc::rd32(bytes + 68), account = bc::rd32(bytes + 72);
#if TC_UNIFIED
  if (market != s.chain) return WRONG_MARKET;   // the chain's MARKET (contract 14.1), not a section
#else
  if (market != s.market.market) return WRONG_MARKET;
#endif
  if (account >= R) return UNKNOWN_ACCOUNT;
  if (!consistent(s)) return CORRUPT_STATE;
  const uint64_t total = bc::rd64(body);
  const bool opening = bc::names_key(body);
  // Every entry: a granted signer (strictly increasing, so each counts once), its total at or above the
  // request's, its signature over its own total (and an opening deposit's key hash).
  uint8_t message[bc::KEY_MESSAGE_BYTES];
  int last = -1;
  for (uint32_t e = 0; e < entries; ++e) {
    const uint8_t* entry = bytes + SIGNED + 2 + e * bc::ENTRY_BYTES;
    const uint32_t signer = entry[0];
    const uint64_t observed = bc::rd64(entry + 1);
    if (int(signer) <= last || signer >= bc::hot_count || !(bc::hot_purposes[signer] & 1u /* HOT_RECEIPTS */) ||
        observed < total) return BAD_SIGNATURE;
    last = int(signer);
#if TC_SPOT || TC_UNIFIED
    // Kind 23: the AMBA observation, or with a key named an AMBA opening deposit (open-amba/v1, 112 bytes).
    if (amba && opening) bc::open_amba_message(message, bytes + 32, market, account, observed, body + 8); else
    if (amba) bc::deposit_amba_message(message, bytes + 32, market, account, observed); else
#endif
    if (opening) bc::deposit_key_message(message, bytes + 32, market, account, observed, body + 8);
    else bc::deposit_message(message, bytes + 32, market, account, observed);
    // The hot keys were found canonical and of prime order when their grants were accepted.
    if (!crypto::ed25519::verify_valid_key(bc::hot[signer], 32, message,
                                           opening ? bc::KEY_MESSAGE_BYTES : bc::MESSAGE_BYTES, entry + 9, 64,
                                           scratch.ed))
      return BAD_SIGNATURE;
  }
  // An opening deposit: a keyless slot, bound to no other key (a slot holds one key's deposits until its OPEN).
  if (opening && (root_keyed(s, account) ||
                  (s.roots[account].revoked && s.roots[account].revoked != funding_tag(body + 8))))
    return ACCOUNT_TAKEN;
#if TC_UNIFIED
  // The unified row: each asset's own received total (contract 3.3, BRIDGE_IN).
  if (total <= (amba ? s.market.rows[account].amba_received : s.market.rows[account].usdc_received))
    return ALREADY_EXECUTED;
#elif TC_SPOT
  // The spot market: each asset's own received total (tc.cuh do_cash, the asset in side).
  if (total <= (amba ? s.market.accounts[account].base_received : s.market.accounts[account].quote_received))
    return ALREADY_EXECUTED;
#else
  if (total <= s.market.accounts[account].received) return ALREADY_EXECUTED;
#endif
  return APPLIED;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_bridge_deposit(State<R,S,H>& s, const Genesis<R>& genesis,
                                                              const uint8_t* bytes, uint32_t length, Result& result,
                                                              Scratch& scratch) {
  namespace bc = tc::bridge_chain;
  result = {};
  constexpr uint32_t SIGNED = HEADER_BYTES + 64;
  uint32_t form = 0;
  const Admission refused = deposit_refusal(s, genesis, bytes, length, scratch, &form);
  if (refused != APPLIED) {
    if (refused == MALFORMED && form) ++bc::counts[2];
    else if (refused == BAD_SIGNATURE) ++bc::counts[1];
    else if (refused == ALREADY_EXECUTED) ++bc::counts[3];
    return refused;
  }
  const uint8_t* body = bytes + HEADER_BYTES;
  const uint32_t market = bc::rd32(bytes + 68), account = bc::rd32(bytes + 72);
  const uint64_t total = bc::rd64(body);
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  uint8_t id[32];
  {
    const uint8_t request_domain[32] = "amoeba/tensor/request/v1";
    Sha256 h; sha_init(&h); sha_update(&h, request_domain, 32); sha_update(&h, bytes, SIGNED); sha_final(&h, id);
  }
  TxVector tx = {};
  tx.version = VERSION; tx.op = OP_BRIDGE_IN; tx.market = market; tx.account = account; tx.reserved[0] = total;
#if TC_UNIFIED
  // The unified engine (contract 14.8): BRIDGE_IN is a row op; the first live section in directory order takes its
  // position (none: the engine refuses it BAD_MARKET and credits nothing; the same total sent again later credits it).
  const bool amba = bc::rd32(bytes + 64) == bc::FUND_KIND;   // kind 23: amba; kind 12: usdc
  tx.side = amba ? uni::ASSET_AMBA : uni::ASSET_USDC;
  tx.market = 0;
  for (uint32_t i = 0; i < s.market.directory_count && !tx.market; ++i)
    if (s.market.directory[i].state == uni::DIR_LIVE) tx.market = s.market.directory[i].market;
  uni::apply_request(&s.market, &tx, &result.trade, id, unified_marks(s));
  if (bc::names_key(body) && (amba ? s.market.rows[account].amba_received : s.market.rows[account].usdc_received))
    s.roots[account].revoked = funding_tag(body + 8);
  result.kind = amba ? bc::FUND_KIND : bc::DEPOSIT_KIND;
#else
#if TC_SPOT
  const bool amba = bc::rd32(bytes + 64) == bc::FUND_KIND;   // kind 23: the base (AMBA); kind 12: the quote (USDC)
  tx.side = amba ? ASSET_BASE : ASSET_QUOTE;
#endif
#if TC_SETTLEMENT
  // Closed or Final: refused as a deposit is (apply_with), its own position and outcome.
  if (s.settle.record.phase != settle::PHASE_OPEN
#if TC_MARKET_TRANSFER
      && market != xfer::home
#endif
     ) settle::refuse_closed(s.market, tx, result.trade, id); else
#endif
  merkle::apply_event_kept(&s.market, &s.kept, &tx, &result.trade, id);
  // An opening deposit that credited the slot binds it to its key (auth.cuh open_funded), for that key's OPEN.
#if TC_SPOT
  // An opening deposit of either asset that credited the slot binds it to its key.
  if (bc::names_key(body) && (amba ? s.market.accounts[account].base_received : s.market.accounts[account].quote_received))
    s.roots[account].revoked = funding_tag(body + 8);
#else
  if (bc::names_key(body) && s.market.accounts[account].received) s.roots[account].revoked = funding_tag(body + 8);
#endif
#if TC_SPOT
  result.kind = amba ? bc::FUND_KIND : bc::DEPOSIT_KIND;
#else
  result.kind = bc::DEPOSIT_KIND;
#endif
#endif  // TC_UNIFIED
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position - 1) % H];
  saved = {}; saved.account = account; saved.root = 2; saved.session = 0; saved.nonce = total;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  ++bc::counts[0];
  return APPLIED;
}
#if TC_MARKET_TRANSFER
// A slot an opening transfer with tag T may credit and bind: keyless, and funded for T already, or funded for no key
// and empty (money an untagged credit left in a keyless slot is not given to the next key that binds it).
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN bool open_target(const State<R,S,H>& s,uint32_t a,uint64_t open_tag) {
  return !root_keyed(s,a) &&
         (s.roots[a].revoked==open_tag || (!s.roots[a].revoked && s.market.accounts[a].collateral==0));
}
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ Admission transfer_refusal(const State<R,S,H>& s,const Genesis<R>& genesis,
    const uint8_t* bytes,uint32_t length,Scratch& scratch,uint32_t& source,uint32_t& credited) {
  namespace bc=bridge_chain;
  if ((length!=365 && length!=430) || !transfer_request(bytes,length) || read32(bytes+76) || read64(bytes+80) ||
      read64(bytes+88) || read32(bytes+96)!=64 || read32(bytes+100) || read32(bytes+108) ||
      (read64(bytes+160) && (read64(bytes+160)&7)!=1) ||
      xfer::read(bytes+168,2)!=length-170 || !read64(bytes+112) || !read64(bytes+120)) return MALFORMED;
  if (!equal(bytes+32,signing_chain(genesis.id),32)) return WRONG_GENESIS;
  const uint32_t dm=read32(bytes+68), a=read32(bytes+72), sm=read32(bytes+104);
  auto* x=xfer::section(s.market);
  source=xfer::peer(x,sm);
  if (dm!=s.market.market || sm==dm || source==xfer::count) return WRONG_MARKET;
  if (a>=R) return UNKNOWN_ACCOUNT;
  if (!consistent(s)) return CORRUPT_STATE;
  auto* lane=xfer::lane(x,source);
  const uint64_t seq=read64(bytes+112);
  const uint64_t open_tag=read64(bytes+160);
  uint8_t m[200]; bc::observation(m,bytes+32,lane+8,genesis.id,dm,sm,a,seq,read64(bytes+120),bytes+128,open_tag);
  int prev=-1;
  for (unsigned at=170;at<length;at+=65) {
    const unsigned who=bytes[at];
    if (int(who)<=prev || who>=bc::hot_count || !(bc::hot_purposes[who]&1) ||
        !crypto::ed25519::verify_valid_key(bc::hot[who],32,m,200,bytes+at+1,64,scratch.ed)) return BAD_SIGNATURE;
    prev=int(who);
  }
  const uint64_t cursor=read64(lane+48);
  if (seq<=cursor) return ALREADY_EXECUTED;
  if (seq-1!=cursor) return NONCE_GAP;
  // An opening transfer (open tag T, the shared-USDC spec, section 10) credits the slot it names only when
  // that slot is keyless and funded for no other key; else the next such slot after it (wrapping). None: refused.
  credited=a;
  if (open_tag && !open_target(s,a,open_tag)) {
    credited=R;
    for (uint32_t n=1;n<R && credited==R;++n) { const uint32_t c=a+n<R ? a+n : a+n-R; if (open_target(s,c,open_tag)) credited=c; }
    if (credited==R) return ACCOUNT_TAKEN;
  }
  return APPLIED;
}
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ Admission apply_transfer_credit(State<R,S,H>& s,const Genesis<R>& genesis,
    const uint8_t* bytes,uint32_t length,Result& result,Scratch& scratch) {
  result={};
  uint32_t source, credited;
  auto why=transfer_refusal(s,genesis,bytes,length,scratch,source,credited);
  if (why!=APPLIED) return why;
#if TC_MAKER_SLOTS
  if (s.market.executed>=slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed==UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  uint8_t id[32]; const char domain[32]="amoeba/tensor/request/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,bytes,168); sha_final(&h,id);
  TxVector tx={}; tx.op=OP_TRANSFER_IN; tx.market=s.market.market; tx.account=credited;
  tx.target=source; tx.nonce=read64(bytes+112); tx.reserved[0]=read64(bytes+120);
  merkle::apply_event_kept(&s.market,&s.kept,&tx,&result.trade,id);
  // An opening transfer that credited the slot binds it to the tag's key, as an opening deposit does.
  if (read64(bytes+160) && result.trade.status==STATUS_ACCEPTED && result.trade.notional)
    s.roots[credited].revoked=read64(bytes+160);
  result.kind=bridge_chain::TRANSFER_KIND; result.position=s.market.executed;
  auto& saved=s.receipts[(result.position-1)%H]; saved={}; saved.account=tx.account; saved.root=2;
  saved.nonce=tx.nonce; __builtin_memcpy(saved.request,id,32);
  if (s.receipt_count<H) ++s.receipt_count;
  return record(s,genesis,result) ? APPLIED : CORRUPT_STATE;
}
#endif
#endif
} // namespace tc::auth
