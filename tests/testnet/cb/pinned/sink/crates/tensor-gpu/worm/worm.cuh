// The worm guard in core B (TC_WORM_GUARD, off by default; docs/worm.md).
//
// A maker model's output reaches the chain as events of a range: WORM (one sender's signed section for one slot)
// followed by WORM_PLACE events (one a quote of that section). Every validator applies them exactly, here and in
// auth.cuh apply_worm: WORM checks the sender's signature, that the sender is the slot's home, that its seq is new
// and its model the slot's active one, runs the guard (spec 2 section 3.3) against the state at its position,
// cancels the slot's resting quotes (unless the kept set is unchanged) and records the plan; each WORM_PLACE then
// rests one kept quote as an ORDINARY post-only order of the slot's owner, its id its own stream position. Worm
// events may sit anywhere in a range: the walk applies them as barriers and re-checks its book map for every run
// after a barrier (core_b_exec.cuh exec_walk). The table is consensus state: its running digest enters the state
// root (auth::seal).
#pragma once

namespace tc::worm {
// Request kinds (docs/transactions.md): 9 CASH, 10 OPEN, 11 KEY, 12 the bridge deposit; then these.
constexpr uint32_t WORM_KIND = 13, PLACE_KIND = 14;
constexpr uint32_t SLOTS = 256, LEVELS = 8, QUOTES = 2 * LEVELS, SENDERS = 4;
constexpr uint32_t NO_OWNER = 0xFFFFFFFFu, HEAD_BYTES = 104;
// WORM body: slot u16, flags u8 (bit 0 withdraw), levels u8, model[8], state_position u64, state_id[8],
// card_time u64, digest[32] (spec 2 Q7), then 2 * levels quotes {price u16, size u32}, bids then asks by level.
constexpr uint32_t WORM_FIXED = 2 + 1 + 1 + 8 + 8 + 8 + 8 + 32, QUOTE_BYTES = 6;
TC_FN uint32_t worm_body(uint32_t levels) { return WORM_FIXED + 2 * levels * QUOTE_BYTES; }
// WORM_PLACE body: slot u16, index u8 (the section's quote index), pad u8, seq u64 (the WORM's), pad u32.
constexpr uint32_t PLACE_BODY = 16;
constexpr uint32_t VOTE_MAGIC = 0x314d5257u;  // "WRM1": a vote datagram's trailing worm part (slice 4)
constexpr uint32_t SIGNATURE_BYTES = 64;  // the sender's Ed25519 hot key (WORM); WORM_PLACE carries none
// Statuses in a worm event's result head (result.trade.status): what the guard did.
constexpr uint8_t PLACED = 4, OMITTED = 5, PLANNED = 6, UNCHANGED = 7, WITHDRAWN = 8;

TC_FN uint32_t le16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
TC_FN uint32_t le32w(const uint8_t* p) { return le16(p) | le16(p + 2) << 16; }
TC_FN uint64_t le64w(const uint8_t* p) { return uint64_t(le32w(p)) | uint64_t(le32w(p + 4)) << 32; }

struct Quote { uint8_t side, kept; uint16_t price; uint32_t size; };
struct Slot {
  uint32_t owner, home;            // the owner's account (NO_OWNER: empty); the home validator (spec 3 O2)
  uint8_t model[8];                // the active model's id (first 8 bytes of its hash)
  // The guard (spec 2 section 3.2's fields used here): quote levels a side, band around the reference
  // (ticks), size of one quote, position limit (lots), and max_age in positions (state_position to here).
  uint32_t levels_max, band, max_size, position_limit;
  uint64_t max_age;
  uint64_t last_seq;               // the last seq of a WORM applied for this slot (strictly increasing)
  uint64_t pending_seq;            // the WORM whose WORM_PLACEs may follow (0: none)
  uint8_t nplan, unchanged, nresting, pad;
  uint32_t pad2;
  Quote plan[QUOTES];              // the pending section's quotes, by index, with the guard's verdict
  uint64_t resting[QUOTES];        // stream positions of the slot's resting quotes (ordinary orders)
  uint16_t resting_price[QUOTES];
  uint8_t resting_side[QUOTES];
};
// The market's oracle mark (3 December 2026: with no two-sided outside book the guard's reference is the
// oracle index, as the Solana maker quoted around the index): the last OP_ORACLE_PRICE import (settle/chain.cuh) as a
// tick (settle::oracle_tick of the market's terms; production's grid: tick = value), the import's oracle position n and
// the stream position it was applied at. Absent (present 0) until the first import of the term (the table starts
// empty each term, as its slots do).
struct Mark {
  uint64_t n, position;
  uint16_t tick;
  uint8_t present, pad[5];
};
static_assert(sizeof(Mark) == 24, "the mark record hashes as 24 bytes");
// An OP_ORACLE_PRICE import whose n is not above the mark's: refused with this reason, nothing changed (its position
// taken, as every refusal's). 13 is the slots layer's SLOT_QUOTE, 14 MARKET_CLOSED, 15 COLLATERAL_SHORT, 16 CREDIT_OWNER.
constexpr uint8_t MARK_NOT_NEWER = 17;
struct Table {
  Slot slots[SLOTS];
  uint8_t senders[SENDERS][32];    // the validators' hot keys (the committee's), checked against WORM signatures
  Mark mark;                       // the oracle mark (above); folded into the digest when an import sets it
  uint8_t digest[32];              // running digest of every change (committed through auth::seal); last
};

// The table digest moves with every slot record a worm event writes: H(domain || digest || slot || record).
static __device__ __noinline__ void slot_changed(Table& t, uint32_t slot) {
  Sha256 h; sha_init(&h);
  const uint8_t domain[32] = "amoeba/tensor/worm-table/v1";
  sha_update(&h, domain, 32); sha_update(&h, t.digest, 32);
  uint8_t s[2] = {uint8_t(slot), uint8_t(slot >> 8)};
  sha_update(&h, s, 2);
  sha_update(&h, &t.slots[slot], sizeof(Slot));
  sha_final(&h, t.digest);
}
// The digest moves when an import sets the mark: H(mark domain || digest || mark record). A term with no mark import
// keeps every digest (and so every state root) it had before the mark.
static __device__ __noinline__ void mark_changed(Table& t) {
  Sha256 h; sha_init(&h);
  const uint8_t domain[32] = "amoeba/tensor/worm-mark/v1";
  sha_update(&h, domain, 32); sha_update(&h, t.digest, 32);
  sha_update(&h, &t.mark, sizeof(Mark));
  sha_final(&h, t.digest);
}
TC_FN void table_init(Table& t) {
  for (uint32_t i = 0; i < SLOTS; ++i) { t.slots[i] = {}; t.slots[i].owner = NO_OWNER; }
  for (uint32_t v = 0; v < SENDERS; ++v) for (uint32_t i = 0; i < 32; ++i) t.senders[v][i] = 0;
  t.mark = {};
  for (uint32_t i = 0; i < 32; ++i) t.digest[i] = 0;
}

TC_FN bool is_worm(const uint8_t* bytes, uint32_t length) {
  if (length < HEAD_BYTES + 2) return false;
  const uint32_t kind = le32w(bytes + 64);           // the kind first: one word rules out every other request
  if (kind != WORM_KIND && kind != PLACE_KIND) return false;
  const uint8_t domain[32] = "amoeba/tensor/auth/v1";
  for (unsigned i = 0; i < 32; ++i) if (bytes[i] != domain[i]) return false;
  return true;
}
TC_FN uint32_t kind_of(const uint8_t* bytes) { return le32w(bytes + 64); }

// The header: domain, genesis, kind, market, account (the slot's owner), nonce (WORM: the sender's seq;
// WORM_PLACE: 0), session (WORM: the sender validator; WORM_PLACE: 0), body length, then the body, a u16
// signature length and the signature (64 bytes for WORM, none for WORM_PLACE).
struct Parsed {
  uint32_t kind, market, account, body_len, signed_len, sender;
  uint64_t seq;
  const uint8_t *body, *signature;
};
TC_FN bool parse(const uint8_t* bytes, uint32_t length, Parsed& p) {
  if (!is_worm(bytes, length) || le32w(bytes + 76) || le32w(bytes + 100)) return false;
  p.kind = kind_of(bytes); p.market = le32w(bytes + 68); p.account = le32w(bytes + 72);
  p.seq = le64w(bytes + 80); p.sender = uint32_t(le64w(bytes + 88)); p.body_len = le32w(bytes + 96);
  p.body = bytes + HEAD_BYTES; p.signed_len = HEAD_BYTES + p.body_len;
  if (p.body_len > 1024 || length < p.signed_len + 2) return false;
  const uint32_t sig = le16(bytes + p.signed_len);
  p.signature = bytes + p.signed_len + 2;
  if (length != p.signed_len + 2 + sig) return false;
  if (p.kind == WORM_KIND) {
    if (p.body_len < WORM_FIXED) return false;
    const uint32_t levels = p.body[3];
    if (levels > LEVELS || p.body_len != worm_body(levels) || (p.body[2] & ~1u) || sig != SIGNATURE_BYTES ||
        p.sender >= SENDERS || le64w(bytes + 88) >= SENDERS || !p.seq) return false;
  } else {
    if (p.body_len != PLACE_BODY || sig || p.seq || le64w(bytes + 88) || p.body[3] || le32w(p.body + 12)) return false;
  }
  return le16(p.body) < SLOTS;
}

// The outside mid (spec 2 section 3.1): floor((xb + xa) / 2) over orders not of the slot's owner, so a worm never sets
// its own reference. It moves R only near the oracle mark (reference, below).
TC_FN bool level_has_other(const MarketState& m, uint32_t side, uint32_t price, uint32_t owner) {
  for (uint32_t at = m.levels[side][price].head; at != NIL; at = m.orders[at].next)
    if (m.orders[at].account != owner) return true;
  return false;
}
static __device__ __noinline__ uint32_t other_best(const MarketState& m, uint32_t side, uint32_t owner) {
  if (side == BID) {
    for (int32_t p = int32_t(TICKS) - 1; p >= 0; --p)
      if (m.levels[BID][p].head != NIL && level_has_other(m, BID, uint32_t(p), owner)) return uint32_t(p);
  } else {
    for (uint32_t p = 0; p < TICKS; ++p)
      if (m.levels[ASK][p].head != NIL && level_has_other(m, ASK, p, owner)) return p;
  }
  return NIL;
}

// The guard's reference R: the fresh oracle mark, which the outside book may move by at most ANCHOR_TICKS (security
// finding 1, fixed 8 December 2026; docs/worm.md, "The per-quote test"). Fresh: the mark
// was applied at most the slot's max_age positions ago, the same bound (and unit: positions, spec 2 section 3.2's
// time_unit 0) the guard puts on the model's input; the card has no agreed clock in this line (TC_NODE_TIME off). With a
// fresh mark: when both sides have an outside order, the outside mid held to [mark - ANCHOR_TICKS, mark + ANCHOR_TICKS]
// (and to the grid); else the mark (3 December 2026). With no fresh mark: ABSENT (-1: every quote fails test 3,
// the slot withdraws), whatever the outside book holds.
// Before 8 December R was the bare outside mid whenever both sides held any outside order, of any size: two 1-lot orders
// set it anywhere, the house quoted around it, and a second account traded the house's collateral away by moving them.
// ANCHOR_TICKS is the runtime's smallest quote distance (tensor/worm/worm.cu k_head and worm.py quantize: a level rests at
// least 1 tick from R), not a new knob: with R within 1 tick of the mark, every runtime bid is at most the mark and every
// runtime ask at least it, so buying from or selling to the house never beats the mark. The runtime holds its R the
// same way (k_features), so the guard keeps the house's own quotes.
constexpr int32_t ANCHOR_TICKS = 1;
static __device__ __noinline__ int32_t reference(const MarketState& m, const Table& t, const Slot& slot) {
  if (!(t.mark.present && t.mark.position <= m.executed && m.executed - t.mark.position <= slot.max_age)) return -1;
  const int32_t mark = int32_t(t.mark.tick < TICKS ? t.mark.tick : TICKS - 1);
  const uint32_t b = other_best(m, BID, slot.owner), a = other_best(m, ASK, slot.owner);
  if (b == NIL || a == NIL) return mark;
  const int32_t lo = mark > ANCHOR_TICKS ? mark - ANCHOR_TICKS : 0;
  const int32_t hi = mark + ANCHOR_TICKS < int32_t(TICKS) ? mark + ANCHOR_TICKS : int32_t(TICKS) - 1;
  const int32_t mid = int32_t((b + a) / 2);
  return mid < lo ? lo : mid > hi ? hi : mid;
}

// The guard's per-quote tests (spec 2 section 3.3, in its order) over the section's quotes; writes the plan with
// each quote's verdict and returns how many were kept. Post-only is tested again when each one is placed.
static __device__ __noinline__ uint32_t guard(const Slot& slot, const uint8_t* body, int32_t r, int64_t net,
                                              Quote* plan, uint32_t& n) {
  const uint32_t levels = body[3];
  const uint8_t* q = body + WORM_FIXED;
  n = 2 * levels;
  uint32_t kept = 0;
  int64_t bids = net, asks = net;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t side = i < levels ? BID : ASK, level = i < levels ? i : i - levels;
    const uint32_t price = le16(q + QUOTE_BYTES * i), size = le32w(q + QUOTE_BYTES * i + 2);
    Quote& out = plan[i];
    out = {uint8_t(side), 0, uint16_t(price), size};
    if (!size) continue;                                                       // no quote at that level
    if (level >= slot.levels_max) continue;                                    // 1
    if (price >= TICKS || size > slot.max_size) continue;                      // 2
    if (r < 0) continue;                                                       // 3: R absent
    const int32_t d = int32_t(price) - r;
    if ((d < 0 ? -d : d) > int32_t(slot.band)) continue;                       // 3: band
    if (side == BID) { if (bids + int64_t(size) > int64_t(slot.position_limit)) continue; bids += size; }
    else { if (asks - int64_t(size) < -int64_t(slot.position_limit)) continue; asks -= size; }  // 4
    out.kept = 1; ++kept;
  }
  return kept;
}
}  // namespace tc::worm
