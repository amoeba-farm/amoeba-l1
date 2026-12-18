// Maker slots, the guard layer: constants, the 32-byte guard vector (version 3),
// the slot bank and its record, and the book helpers placement needs.
//
// Device port of tests/slots_model/reference.py (the exact CPU reference; spec
// summarised in docs/worm.md). Exact integer
// arithmetic only. Written to be included by the chain's market execution later;
// NOT wired into it: nothing under kernels/ includes this directory.
//
// Why this is not under kernels/: tensor-gpu's build.rs reruns on any change in
// kernels/ ("cargo:rerun-if-changed=kernels") and rebuilds every chain kernel.
// Wiring moves these headers there.
//
// The market is the chain's own MarketState (tc.cuh): its levels, order entries,
// free list, best prices and balances. Slot quotes are ordinary Order entries
// whose `position` carries the quote id (bit 63 set).
#pragma once
#if TC_UNIFIED
// The unified engine (TC_UNIFIED) takes only the byte writers and hash helpers below (the request ids of imports,
// settle/chain.cuh, protocol/receipts.cuh); the slot layer over MarketState is not compiled.
#include "../kernels/commitment/unified.cuh"
#else
#include "../kernels/commitment/market.cuh"
#endif

namespace tc::slots {
#if !TC_UNIFIED
using tc::merkle::GROUP;
#endif

// ---- Constants (reference.py "Slot constants", "Chain constants") -------------
constexpr uint32_t SLOT_BANK = 256, MAX_LEVELS = 8, QUOTES_MAX = 2 * MAX_LEVELS;
constexpr uint64_t SLOT_BIT = uint64_t(1) << 63;
constexpr uint32_t GEN_BITS = 51;
constexpr uint64_t POSITION_LAST = (uint64_t(1) << 63) - 1;
constexpr uint32_t NO_OWNER = 0xFFFFFFFFu;
constexpr uint8_t SLOT_QUOTE = 13;  // Reason: a cancel naming a slot quote (spec 1 section 5.4)

constexpr uint8_t GUARD_VERSION = 3, FLAG_ENABLED = 0x01, FLAG_TIME_UNIT = 0x02;
constexpr uint8_t REF_MID = 1, REF_ORACLE = 2, REF_LAST_FILL = 3;

enum Status : uint8_t { EMPTY, INVALID, DISABLED, NO_MODEL_STATUS, LAPSED, WAITING, LATCHED_JUMP, ACTIVE };

constexpr uint8_t SLOT_ACTIVATE = 4, SLOT_GUARD = 5, SLOT_DISABLE = 6;
constexpr uint32_t BODY_BYTES = 64;
constexpr uint32_t CONTROL_OK = 0, SLOT_NOT_OWNER = 16, SLOT_STALE = 17, SLOT_INVALID_PARAMS = 18,
                   SLOT_UNKNOWN = 19, SLOT_ACTIVATION_BOUND = 20;
constexpr uint32_t ACTIVATIONS_MAX = 4, ACTIVATION_WINDOW = 64;  // placeholders (reference.py)

// The design answers as the reference fixes them (Rules defaults). Only node
// time is a run-time choice; the others are the approved constants.
struct Rules { bool node_time; };

// Section entries (spec 2 section 4.1).
constexpr uint8_t ENTRY_WITHDRAW = 0x01;
constexpr uint32_t ENTRY_HEADER = 36, OUTPUT_DIGEST_BYTES = 32, ENTRY_HEAD = ENTRY_HEADER + OUTPUT_DIGEST_BYTES;
constexpr uint32_t QUOTE_BYTES = 6;  // price u16, size u32
constexpr uint32_t SECTION_MAX_BYTES = 2 + SLOT_BANK * (ENTRY_HEAD + 2 * MAX_LEVELS * QUOTE_BYTES);

// ---- Little-endian byte access (wire bytes need not be aligned) ------------------
TC_FN uint16_t ld16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
TC_FN uint32_t ld32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
TC_FN uint64_t ld64(const uint8_t* p) { return uint64_t(ld32(p)) | uint64_t(ld32(p + 4)) << 32; }

// SHA-256 calls kept out of line: tc.cuh's sha_update and sha_final are inline
// and would otherwise be copied into every caller (build time and code size).
static __device__ __noinline__ void sha_bytes(Sha256* h, const void* data, uint32_t n) { sha_update(h, data, n); }
static __device__ __noinline__ void sha_done(Sha256* h, uint8_t* out) { sha_final(h, out); }

// A byte sink: hashes, copies, or both. Encodings are written field by field in
// the reference's struct formats, so no device layout or padding reaches a hash.
struct Writer {
  Sha256* h;       // null: do not hash
  uint8_t* out;    // null: do not copy
  uint64_t at, cap;
  bool overflow;
};
TC_FN Writer writer(Sha256* h, uint8_t* out, uint64_t cap) { return Writer{h, out, 0, cap, false}; }
static __device__ __noinline__ void put(Writer& w, const void* data, uint32_t n) {
  if (w.h) sha_bytes(w.h, data, n);
  if (w.out) {
    const uint8_t* p = (const uint8_t*)data;
    for (uint32_t i = 0; i < n; ++i) {
      if (w.at + i < w.cap) w.out[w.at + i] = p[i]; else w.overflow = true;
    }
  }
  w.at += n;
}
// COMPILER HAZARD (CUDA 12.8 and 12.9, maker-slots-integration record): an inline
// helper holding a small local buffer, called while a caller's local array was
// live and later passed by pointer, was given the caller's stack address and
// overwrote it. So no helper here keeps a scratch buffer: integers and domains
// go byte by byte, out of line, straight into the hash state and the output.
// Rule for every line of slot code: no inline helper with a local scratch
// buffer while a caller's local array is live; chain helpers that have one are
// called through the out-of-line wrappers below.
static __device__ __noinline__ void sha_byte(Sha256* s, uint32_t v) {
  s->total += 1;
  s->buf[s->fill++] = uint8_t(v);
  if (s->fill == 64) { sha_block(s, s->buf); s->fill = 0; }
}
static __device__ __noinline__ void writer_byte(Writer& w, uint32_t v) {
  if (w.h) sha_byte(w.h, v);
  if (w.out) { if (w.at < w.cap) w.out[w.at] = uint8_t(v); else w.overflow = true; }
  w.at += 1;
}
// The low n bytes of v, little-endian.
static __device__ __noinline__ void put_le(Writer& w, uint64_t v, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) writer_byte(w, uint32_t(v >> (8 * i)) & 0xFF);
}
TC_FN void put8(Writer& w, uint8_t v) { put_le(w, v, 1); }
TC_FN void put16(Writer& w, uint16_t v) { put_le(w, v, 2); }
TC_FN void put32(Writer& w, uint32_t v) { put_le(w, v, 4); }
TC_FN void put64(Writer& w, uint64_t v) { put_le(w, v, 8); }
// The tree's domain rule: the name zero-padded to 32 bytes (commitment_v2_model.domain).
static __device__ __noinline__ void put_domain(Writer& w, const char* name) {
  bool ended = false;
  for (int i = 0; i < 32; ++i) {
    if (i == 31 || !name[i]) ended = true;
    writer_byte(w, ended ? 0u : uint32_t(uint8_t(name[i])));
  }
}
static __device__ __noinline__ void domain_hash(Sha256& h, const char* name) {
  Writer w = writer(&h, nullptr, 0);
  put_domain(w, name);
}
// Integers into a bare hash state (format 2's hash_u32/hash_u64, without their buffer).
static __device__ __noinline__ void hash_le(Sha256& h, uint64_t v, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) sha_byte(&h, uint32_t(v >> (8 * i)) & 0xFF);
}

#if !TC_UNIFIED
// ---- The guard vector, version 3 (spec 2 section 3.2; "<BBBBHHIIIIQ") ------------
struct Guard {
  uint8_t version, flags, ref, levels_max;
  uint16_t band, jump_bound;
  uint32_t max_size, position_limit, lapse, max_age;
  uint64_t reserved;
};
TC_FN Guard guard_decode(const uint8_t* raw) {
  Guard g;
  g.version = raw[0]; g.flags = raw[1]; g.ref = raw[2]; g.levels_max = raw[3];
  g.band = ld16(raw + 4); g.jump_bound = ld16(raw + 6);
  g.max_size = ld32(raw + 8); g.position_limit = ld32(raw + 12); g.lapse = ld32(raw + 16);
  g.max_age = ld32(raw + 20); g.reserved = ld64(raw + 24);
  return g;
}
TC_FN bool guard_enabled(const Guard& g) { return g.flags & FLAG_ENABLED; }
TC_FN bool guard_time_unit(const Guard& g) { return g.flags & FLAG_TIME_UNIT; }

// reference.guard_valid: every field in range whether or not the slot is enabled.
static __device__ __noinline__ bool guard_valid(const uint8_t* raw, Rules rules) {
  Guard g = guard_decode(raw);
  if (g.version != GUARD_VERSION) return false;
  if (g.flags & ~(FLAG_ENABLED | FLAG_TIME_UNIT)) return false;
  if ((g.flags & FLAG_TIME_UNIT) && !rules.node_time) return false;
  if (g.ref != REF_MID && g.ref != REF_ORACLE && g.ref != REF_LAST_FILL) return false;
  if (g.levels_max < 1 || g.levels_max > MAX_LEVELS) return false;
  if (g.band < 1 || g.band > TICKS - 1) return false;
  if (g.jump_bound > TICKS - 1) return false;
  if (g.max_size < 1) return false;
  if (g.lapse < 1) return false;
  return g.reserved == 0;
}

// ---- The slot bank ---------------------------------------------------------------
// One placed quote: "<QBBHI" (id, side, level, price, size), 16 bytes.
struct SlotQuote {
  uint64_t id;
  uint8_t side, level;
  uint16_t price;
  uint32_t size;
};
static_assert(sizeof(SlotQuote) == 16, "a quote record is 16 bytes");

// reference.SlotRecord. The device layout is not the encoding: slot_record_put
// writes the reference's bytes (372 of them) field by field.
struct SlotRecord {
  uint32_t owner;
  uint8_t guard[32], model[32];
  uint64_t seq, d_owner, t_owner;
  uint8_t status, latched, capacity, nquotes;
  uint32_t act_count;
  uint64_t generation, act_window;
  SlotQuote quotes[QUOTES_MAX];
};
constexpr uint32_t SLOT_RECORD_HEAD = 4 + 32 + 32 + 8 * 3 + 3 + 8 + 8 + 4 + 1;  // "<I", guard, model, "<QQQBBBQQIB"
constexpr uint32_t SLOT_RECORD_BYTES = SLOT_RECORD_HEAD + 16 * QUOTES_MAX;
static_assert(SLOT_RECORD_HEAD == 116 && SLOT_RECORD_BYTES == 372, "reference record size");

// Bank.fields' optional u16: "<HB" (value or 0, present).
struct OptPrice { uint16_t value; uint8_t present; };

struct SlotBank {
  uint64_t d;                 // placement points so far
  OptPrice last_fill;         // spec 2 section 3.1 kind 3
  OptPrice r_last[3];         // by kind REF_MID, REF_ORACLE, REF_LAST_FILL
  uint64_t time_last;
  SlotRecord slots[SLOT_BANK];
#if TC_SETTLEMENT
  // The oracle price as a tick, from the latest OP_ORACLE_PRICE import (settle/chain_auth.cuh);
  // absent until the first. Committed: the last of the bank's fields (bank_fields_put).
  OptPrice oracle;
#endif
};

TC_FN void slot_record_default(SlotRecord& r) {
  r.owner = NO_OWNER;
  for (int i = 0; i < 32; ++i) r.guard[i] = r.model[i] = 0;
  r.seq = r.d_owner = r.t_owner = 0;
  r.status = EMPTY; r.latched = r.capacity = r.nquotes = 0;
  r.act_count = 0; r.generation = r.act_window = 0;
  for (uint32_t i = 0; i < QUOTES_MAX; ++i) r.quotes[i] = SlotQuote{0, 0, 0, 0, 0};
}
TC_FN bool zero32(const uint8_t* p) { uint8_t v = 0; for (int i = 0; i < 32; ++i) v |= p[i]; return v == 0; }
// reference: record.encode() == DEFAULT_RECORD. Quotes past nquotes encode as zeros.
TC_FN bool slot_record_is_default(const SlotRecord& r) {
  return r.owner == NO_OWNER && zero32(r.guard) && zero32(r.model) && !r.seq && !r.d_owner && !r.t_owner &&
         !r.status && !r.latched && !r.capacity && !r.generation && !r.act_window && !r.act_count && !r.nquotes;
}
TC_FN void quote_put(Writer& w, const SlotQuote& q) {
  put64(w, q.id); put8(w, q.side); put8(w, q.level); put16(w, q.price); put32(w, q.size);
}
static __device__ __noinline__ void slot_record_put(Writer& w, const SlotRecord& r) {
  put32(w, r.owner); put(w, r.guard, 32); put(w, r.model, 32);
  put64(w, r.seq); put64(w, r.d_owner); put64(w, r.t_owner);
  put8(w, r.status); put8(w, r.latched); put8(w, r.capacity);
  put64(w, r.generation); put64(w, r.act_window); put32(w, r.act_count); put8(w, r.nquotes);
  for (uint32_t i = 0; i < r.nquotes; ++i) quote_put(w, r.quotes[i]);
  for (uint32_t i = r.nquotes; i < QUOTES_MAX; ++i) { put_le(w, 0, 8); put_le(w, 0, 8); }
}
TC_FN void opt_put(Writer& w, OptPrice v) { put16(w, v.present ? v.value : 0); put8(w, v.present); }
TC_FN void bank_fields_put(Writer& w, const SlotBank& b) {
  put64(w, b.d); opt_put(w, b.last_fill);
  for (int k = 0; k < 3; ++k) opt_put(w, b.r_last[k]);
  put64(w, b.time_last);
#if TC_SETTLEMENT
  opt_put(w, b.oracle);  // reference.Bank.fields with oracle_on
#endif
}

// ---- Quote ids (spec 2 section 2.5) ------------------------------------------------
TC_FN uint64_t quote_id(uint32_t slot, uint64_t generation, uint32_t side, uint32_t level) {
  return SLOT_BIT | uint64_t(slot) << 55 | (generation & ((uint64_t(1) << GEN_BITS) - 1)) << 4 |
         uint64_t(side * MAX_LEVELS + level);
}
TC_FN uint32_t quote_slot(uint64_t id) { return uint32_t(id >> 55) & 0xFF; }

// ---- A market with slots ------------------------------------------------------------
// `capacity`: the reference's Market.capacity, the order entries a market may use.
// ORDERS on the chain; smaller in tests. The device keeps every unused entry on
// its free list as tc.cuh does, and placement and resting test live < capacity
// explicitly (the reference's rule), not only "a free entry exists".
struct SlotMarket {
  MarketState market;
  SlotBank bank;
  uint32_t capacity;
};

// ---- Book helpers -------------------------------------------------------------------
TC_FN uint32_t find_order(const MarketState& m, uint32_t side, uint32_t price, uint64_t position) {
  for (uint32_t at = m.levels[side][price].head; at != NIL; at = m.orders[at].next)
    if (m.orders[at].position == position) return at;
  return NIL;
}
TC_FN bool has_room(const SlotMarket& s) { return s.market.live < s.capacity && s.market.free_head != NIL; }

// Append an order at the tail of its level, as tc::do_limit rests a remainder.
TC_FN void rest_order(MarketState& m, uint32_t side, uint32_t price, uint64_t position, uint32_t account,
                      uint32_t qty) {
  uint32_t at = m.free_head;
  Order* order = &m.orders[at];
  m.free_head = order->next;
  Level* lv = &m.levels[side][price];
  order->position = position;
  order->account = account;
  order->remaining = qty;
  order->next = NIL;
  order->prev = lv->tail;
  if (lv->tail != NIL) m.orders[lv->tail].next = at; else lv->head = at;
  lv->tail = at;
  m.live++;
  if (side == BID) { if (m.best_bid == NIL || price > m.best_bid) m.best_bid = price; }
  else if (m.best_ask == NIL || price < m.best_ask) m.best_ask = price;
}

// Does a level hold an order without bit 63 (an outside order)?
TC_FN bool level_has_outside(const MarketState& m, uint32_t side, uint32_t price) {
  for (uint32_t at = m.levels[side][price].head; at != NIL; at = m.orders[at].next)
    if (!(m.orders[at].position & SLOT_BIT)) return true;
  return false;
}
// Best price over levels holding an outside order; NIL for none.
static __device__ __noinline__ uint32_t outside_best(const MarketState& m, uint32_t side) {
  if (side == BID) {
    for (uint32_t p = m.best_bid; p != NIL; p = p == 0 ? NIL : p - 1)
      if (level_has_outside(m, BID, p)) return p;
  } else {
    for (uint32_t p = m.best_ask; p != NIL; p = p + 1 == TICKS ? NIL : p + 1)
      if (level_has_outside(m, ASK, p)) return p;
  }
  return NIL;
}

#endif  // !TC_UNIFIED
}  // namespace tc::slots
