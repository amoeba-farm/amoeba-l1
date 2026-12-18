// Settlement and the oracle imports on the chain (docs/oracle.md),
// built only with -DTC_SETTLEMENT=1. Included by kernels/protocol/auth.cuh before
// its State; the admission of an import row (apply_import) is in chain_auth.cuh.
//
// What lives here:
// - the import request: an unsigned 170-byte request of kind IMPORT_KIND (7, the
//   slot reference's ORACLE_IMPORT placeholder) carried by the leader, whose
//   64-byte body is the stream row (docs/markets.md):
//   OP_CLOSE (target n), OP_SETTLE (target n, reserved[0] value, side source) and,
//   with maker slots or the worm guard on, OP_ORACLE_PRICE (target n, reserved[0] the oracle value);
// - the checked-value ring (Q2): rows the HOST writes after the CPU-side oracle
//   list has checked them. The card compares an import row with its own ring:
//   same row = admit, no row = withhold (no vote, not a refusal), another row
//   under the same (market, op, n) = refuse. The second host hand-in beside the
//   host clock;
// - the phase and settlement record kept in the state (Chain), and the scalar
//   passes the chain's one-thread admission runs: emptying the book, the payout
//   pass in place, and the market's root in its phase (section 7).
//
// The block-level passes of settle.cuh/commit.cuh stay the kernel fixture's
// (tests/settle.cu); the scalar passes below reuse their per-row arithmetic
// (settled_amount, per_lot), their leaf and root hashes (rows_leaf, final_hash,
// closed_hash) and their outcome row (finish_event), so the bytes are the same.
//
// COMPILER HAZARD (slots/bank.cuh): no inline helper with a local scratch buffer;
// the fold of format 2's tree goes through the out-of-line wrappers below.
#pragma once
#if TC_UNIFIED
// The unified engine (the unified contract sections 4 and 14.7): its imports are
// tc::uni::apply_import's (CLOSE, SETTLE, ORACLE_PRICE, CREDIT, ORACLE_OUT, HOUSE_REVENUE, LIST, RETIRE, ROLL, each on
// a section), so the single market's passes (settle.cuh, commit.cuh: the record, the terms, the payout pass and the
// phase roots over MarketState) are not compiled; only the ring, the import request and the list stream are.
#include "../slots/bank.cuh"   // its byte writers and hash helpers only, under TC_UNIFIED
namespace tc::settle {
constexpr uint8_t OP_CLOSE = 3, OP_SETTLE = 4;
constexpr uint8_t MARKET_CLOSED = 14;
constexpr uint8_t PHASE_OPEN = 0, PHASE_CLOSED = 1, PHASE_FINAL = 2;
constexpr uint8_t SOURCE_ORACLE = 0, SOURCE_COUNCIL = 1;
}  // namespace tc::settle
#else
#include "commit.cuh"
#endif

namespace tc::settle {
// The oracle price import (settlement spec section 6, maker slots spec 2 section 2.3).
constexpr uint8_t OP_ORACLE_PRICE = 5;
#if TC_UNIFIED
// Every import of the unified engine (contract 4; tc/unified.cuh uni::IMP_*): CREDIT 7, ORACLE_OUT 8 and HOUSE_REVENUE 9
// are each section's own (no TC_CREDIT or TC_ORACLE_CASH: the single market's switches), and LIST, RETIRE and ROLL.
constexpr uint8_t OP_CREDIT = 7, OP_ORACLE_OUT = 8, OP_HOUSE_REVENUE = 9;
constexpr uint8_t OP_LIST_SECTION = 20, OP_RETIRE = 21, OP_ROLL = 22;
#endif
#if TC_CREDIT
// The credit import (docs/markets.md): target n = the pool's line number for this market,
// reserved[0] = the target line L* in cash units, side (source) 0. 6 is the list stream's OP_LIST.
constexpr uint8_t OP_CREDIT = 7;
#endif
#if TC_ORACLE_CASH
// The oracle's payout (docs/oracle.md): account = the payee (the body's account field, and
// reserved bytes 0..4 of its ring row), target n = oracle_out after it, reserved[0] = the amount.
constexpr uint8_t OP_ORACLE_OUT = 8;
#endif
#if TC_CREDIT && TC_ORACLE_CASH
// The house's revenue into the oracle (docs/oracle.md): account = the credit owner, target
// n = oracle_in after it, reserved[0] = the amount, which must be exactly house_revenue(m) once the market is Final.
// No ring row backs it: its value is the card's own (house_revenue_reason), so any client may send it and every
// validator admits or refuses it alike (chain_auth.cuh apply_import; the actor holds no proposal for its row).
constexpr uint8_t OP_HOUSE_REVENUE = 9;
#endif
// An import request's kind in the auth header (reference.ORACLE_IMPORT).
constexpr uint32_t IMPORT_KIND = 7;
constexpr uint32_t IMPORT_BYTES = 104 + 64 + 2;  // header, the row, a zero signature length

// ---- The checked-value ring (Q2) ------------------------------------------------------
// One 64-byte row an import: market, op, the oracle position n, value, source.
struct RingRow {
  uint32_t market;
  uint8_t op, source, pad[2];
  uint64_t n, value;
  uint8_t reserved[40];
#if TC_NODE_TIME
  // Agreed node time (docs/oracle.md),
  // ADDED at the end so the first 64 bytes keep their layout: this validator's host
  // clock when it posted the row, and a close's expiry in ms (else 0). Host-local:
  // never in the import request (pool_import copies market, op, source, n, value),
  // never compared (ring_check).
  uint64_t posted_ms, due_ms;
#endif
};
#if TC_NODE_TIME
static_assert(sizeof(RingRow) == 80, "a ring row is 64 bytes and the two node-time fields");
#else
static_assert(sizeof(RingRow) == 64, "a ring row is 64 bytes");
#endif
constexpr uint32_t RING_ROWS = 16;
// Written by the host only: row (published % RING_ROWS), then `published` + 1,
// with the row visible before the count. Read by the card only. Not consensus
// state: each validator has its own.
struct Ring {
#if TC_LIST_REPLAY
  // list_replay (docs/oracle.md):
  // 1 while this validator replays its own journal (set by tc_runtime_actor,
  // cleared by tc_runtime_ack once finish_recovery succeeds), then 0. A list row
  // is then applied as recorded (auth::apply_list). Written by the card only, in
  // a word of the padding (the layout is unchanged).
  uint64_t published, list_replay, pad[6];
#else
  uint64_t published, pad[7];
#endif
  RingRow rows[RING_ROWS];
};
enum RingCheck : uint32_t { RING_MATCH, RING_ABSENT, RING_MISMATCH };
// How a state's admissions treat import rows. CHECK (the default, zero): against
// the ring. RECORDED: a replay of this validator's own journal or certified
// history: the row was checked when it was first voted for, so the recorded row
// is applied as it is and the ring is not read.
constexpr uint32_t RING_CHECK = 0, RING_RECORDED = 1;

// A ring row's account: reserved bytes 0..4 (an oracle payout's payee; zero in every other row).
TC_FN uint32_t row_account(const volatile RingRow& row) {
  return uint32_t(row.reserved[0]) | uint32_t(row.reserved[1]) << 8 | uint32_t(row.reserved[2]) << 16 |
         uint32_t(row.reserved[3]) << 24;
}
TC_FN void set_row_account(RingRow& row, uint32_t account) {
  for (unsigned i = 0; i < 4; ++i) row.reserved[i] = uint8_t(account >> (8 * i));
}
#if TC_UNIFIED_INGRESS
// A unified chain's ring row is the import body, field for field (contract 14.7): market, op, source = side, n =
// target, value = reserved[0], reserved bytes 0..4 account, 4..8 price, 8..16 nonce, 16..24 reserved[1], 24..32
// reserved[2], 32..40 zero. The key is (market, op, n); every other field must be equal (MATCH), else MISMATCH.
TC_FN void unified_row_reserved(const TxVector& tx, uint8_t out[40]) {
  for (unsigned i = 0; i < 40; ++i) out[i] = 0;
  for (unsigned i = 0; i < 4; ++i) { out[i] = uint8_t(tx.account >> (8 * i)); out[4 + i] = uint8_t(tx.price >> (8 * i)); }
  for (unsigned i = 0; i < 8; ++i) {
    out[8 + i] = uint8_t(tx.nonce >> (8 * i));
    out[16 + i] = uint8_t(tx.reserved[1] >> (8 * i));
    out[24 + i] = uint8_t(tx.reserved[2] >> (8 * i));
  }
}
static __device__ __noinline__ RingCheck ring_check_unified(const Ring* ring, const TxVector& tx) {
  if (!ring) return RING_ABSENT;
  uint8_t want[40];
  unified_row_reserved(tx, want);
  const volatile Ring* r = ring;
  uint64_t published = r->published;
  __threadfence();
  uint64_t first = published > RING_ROWS ? published - RING_ROWS : 0;
  for (uint64_t i = published; i > first; --i) {  // newest first
    const volatile RingRow& row = r->rows[(i - 1) % RING_ROWS];
    if (row.market != tx.market || row.op != tx.op || row.n != tx.target) continue;
    bool same = row.value == tx.reserved[0] && row.source == tx.side && !row.pad[0] && !row.pad[1];
    for (unsigned k = 0; k < 40; ++k) same = same && row.reserved[k] == want[k];
    return same ? RING_MATCH : RING_MISMATCH;
  }
  return RING_ABSENT;
}
#endif
static __device__ __noinline__ RingCheck ring_check(const Ring* ring, uint32_t market, uint8_t op, uint64_t n,
                                                    uint64_t value, uint8_t source, uint32_t account) {
  if (!ring) return RING_ABSENT;
  const volatile Ring* r = ring;
  uint64_t published = r->published;
  __threadfence();
  uint64_t first = published > RING_ROWS ? published - RING_ROWS : 0;
  for (uint64_t i = published; i > first; --i) {  // newest first
    const volatile RingRow& row = r->rows[(i - 1) % RING_ROWS];
    if (row.market != market || row.op != op || row.n != n) continue;
    return row.value == value && row.source == source && row_account(row) == account ? RING_MATCH : RING_MISMATCH;
  }
  return RING_ABSENT;
}

// ---- The state a market keeps for settlement -----------------------------------------
// record: phase and settlement record (settle.cuh), committed through the market's
// root in its phase (section 7). terms: section 3, set at genesis (today by the
// test that makes the genesis: no genesis field carries them yet).
struct Chain {
#if !TC_UNIFIED
  // (TC_UNIFIED: each section holds its record and terms, tc/unified.cuh Section; none here, so every path that read
  // the single market's fails to compile until it is ported.)
  Record record;
  Terms terms;
#endif
#if TC_FORMAT_B
  // The position of the node this state is built on (auth::set_version, the
  // leader's base_stream): the closed and final roots bind the event root of the
  // leaves after it. NOT committed (the node id binds that root as well).
  uint64_t base;
  uint8_t tag[32];  // the version tag base was recorded under (auth::settle_rebase)
#endif
#if TC_LIST_STREAM
  // The list stream (docs/oracle.md,
  // "Ordering: batches and notes"): the last list row's sequence (the running count) and its batch digest
  // (zero before batch 1). Only the LIST_STREAM market's rows set them. NOT in the
  // state root: set by executing the rows, so every path that executes history
  // (leader, followers, replay, catch-up) holds them, like price_n.
  uint64_t list_seq, list_pad;
  uint8_t list_digest[32];
#endif
#if TC_NODE_TIME
  // The oracle position of the last OP_ORACLE_PRICE import applied (chain_auth.cuh),
  // for the carry rule's price rows (docs/oracle.md).
  // NOT committed: set by executing the import, so every path that
  // executes history (leader, followers, replay, catch-up) holds it.
  uint64_t price_n, price_pad;
#endif
#if TC_RELIST
  uint64_t relist_week, relist_expiry;
#endif
};
#if TC_UNIFIED
#elif TC_COLLATERAL
// Collateral: the rows count cash units with k = CO_K a tick (tc.cuh); a market's
// terms must say the same k.
TC_FN bool terms_valid(const Terms& t) {
#if TC_RELIST
  return t.value_per_tick && t.k && t.k <= CO_K_MAX &&
         t.value_per_tick <= (UINT64_MAX - t.lo_value) / uint64_t(CO_TOP);
#else
  return t.value_per_tick > 0 && t.k == uint64_t(CO_K);
#endif
}
#else
TC_FN bool terms_valid(const Terms& t) {
  return t.value_per_tick > 0 && t.k >= 1 && t.k <= (uint64_t(1) << 32);
}
#endif
#if !TC_UNIFIED
// The oracle value as a tick (section 6): floor((value - lo_value) / value_per_tick)
// held to [0, TICKS - 1], 0 at or below lo_value. Terms must be valid.
TC_FN uint32_t oracle_tick(const Terms& t, uint64_t value) {
  if (value <= t.lo_value) return 0;
  uint64_t q = (value - t.lo_value) / t.value_per_tick;
  return q > TICKS - 1 ? TICKS - 1 : uint32_t(q);
}
#endif

// ---- The import request -----------------------------------------------------------------
TC_FN uint32_t le32(const uint8_t* p) { uint32_t v = 0; for (unsigned i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8 * i); return v; }
TC_FN uint64_t le64(const uint8_t* p) { uint64_t v = 0; for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i); return v; }
TC_CONST uint8_t AUTH_DOMAIN[32] = "amoeba/tensor/auth/v1";
// Is this request an import (by its header's kind)? Its form is checked by parse_import.
TC_FN bool is_import(const uint8_t* bytes, uint32_t length) {
  if (length < 104) return false;
  for (unsigned i = 0; i < 32; ++i) if (bytes[i] != AUTH_DOMAIN[i]) return false;
  return le32(bytes + 64) == IMPORT_KIND;
}
// The header: domain, genesis, kind 7, market, account 0, nonce 0, session 0, body
// 64, then the row and a zero signature length; nothing signs it (the ring is
// what a validator trusts). The row's fields are decoded as auth::parse does a trade's.
TC_FN bool parse_import(const uint8_t* bytes, uint32_t length, TxVector& tx, uint32_t& market) {
  if (length != IMPORT_BYTES || !is_import(bytes, length)) return false;
  if (le32(bytes + 72) || le32(bytes + 76) || le64(bytes + 80) || le64(bytes + 88) || le32(bytes + 96) != 64 ||
      le32(bytes + 100) || bytes[168] || bytes[169])
    return false;
  market = le32(bytes + 68);
  const uint8_t* b = bytes + 104;
  tx = {};
  tx.version = b[0]; tx.op = b[1]; tx.side = b[2]; tx.flags = b[3];
  tx.market = le32(b + 4); tx.account = le32(b + 8); tx.price = le32(b + 12);
  tx.qty = le32(b + 16); tx.pad = le32(b + 20);
  tx.nonce = le64(b + 24); tx.target = le64(b + 32);
  for (unsigned i = 0; i < 3; ++i) tx.reserved[i] = le64(b + 40 + 8 * i);
  bool known = tx.op == OP_CLOSE || tx.op == OP_SETTLE;
#if TC_UNIFIED_INGRESS
  // The unified engine's imports (contract 4): its own rules decide each (an op it does not take is UNKNOWN_OP there).
  known = known || tx.op == OP_ORACLE_PRICE || tx.op == 7 || tx.op == 8 || tx.op == 9 || tx.op == 20 || tx.op == 21 ||
          tx.op == 22;
#if TC_UNIFIED_SPOT_HOUSE
  // The spot house's line and target (contract 21.3): ring rows like every unified import's (14.7).
  known = known || tx.op == 40 || tx.op == 41;
#endif
#endif
#if TC_MAKER_SLOTS || TC_WORM_GUARD
  // TC_WORM_GUARD: the oracle mark, the worm guard's reference while the book is not two-sided (worm.cuh Mark).
  known = known || tx.op == OP_ORACLE_PRICE;
#endif
#if TC_CREDIT
  known = known || tx.op == OP_CREDIT;
#endif
#if TC_ORACLE_CASH
  known = known || tx.op == OP_ORACLE_OUT;
#endif
#if TC_CREDIT && TC_ORACLE_CASH
  known = known || tx.op == OP_HOUSE_REVENUE;
#endif
  return known && tx.market == market;
}
// What the ring row says about this import row: value and source as the row carries them.
#if TC_UNIFIED_INGRESS
// (Contract 14.7: the body's own reserved[0] and side, whatever the op; ring_check_unified compares the rest.)
TC_FN uint64_t row_value(const TxVector& tx) { return tx.reserved[0]; }
TC_FN uint8_t row_source(const TxVector& tx) { return tx.side; }
#else
TC_FN uint64_t row_value(const TxVector& tx) { return tx.op == OP_CLOSE ? 0 : tx.reserved[0]; }
TC_FN uint8_t row_source(const TxVector& tx) { return tx.op == OP_SETTLE ? tx.side : 0; }
#endif

static __device__ __noinline__ void put_le_bytes(uint8_t* p, uint64_t v, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) p[i] = uint8_t(v >> (8 * i));
}
// The leader's import request, built from a ring row (the leader reads the same ring).
static __device__ __noinline__ uint32_t import_request(uint8_t* out, const uint8_t* genesis, const RingRow& row) {
  for (unsigned i = 0; i < IMPORT_BYTES; ++i) out[i] = 0;
  for (unsigned i = 0; i < 32; ++i) { out[i] = AUTH_DOMAIN[i]; out[32 + i] = genesis[i]; }
  put_le_bytes(out + 64, IMPORT_KIND, 4); put_le_bytes(out + 68, row.market, 4); put_le_bytes(out + 96, 64, 4);
  uint8_t* b = out + 104;
#if TC_UNIFIED_INGRESS
  // Contract 14.7: the body is the ring row's fields one to one (the service posts zero where an op uses none).
  b[0] = VERSION; b[1] = row.op; b[2] = row.source;
  put_le_bytes(b + 4, row.market, 4);
  for (unsigned i = 0; i < 8; ++i) {
    if (i < 4) { b[8 + i] = row.reserved[i]; b[12 + i] = row.reserved[4 + i]; }
    b[24 + i] = row.reserved[8 + i]; b[48 + i] = row.reserved[16 + i]; b[56 + i] = row.reserved[24 + i];
  }
  put_le_bytes(b + 32, row.n, 8);
  put_le_bytes(b + 40, row.value, 8);
#else
  b[0] = VERSION; b[1] = row.op; b[2] = row.op == OP_SETTLE ? row.source : 0;
  put_le_bytes(b + 4, row.market, 4);
  put_le_bytes(b + 8, row_account(row), 4);  // an oracle payout's payee; 0 in every other row
  put_le_bytes(b + 32, row.n, 8);
  if (row.op != OP_CLOSE) put_le_bytes(b + 40, row.value, 8);
#endif
  return IMPORT_BYTES;
}

#if !TC_UNIFIED
// (TC_UNIFIED: the credit line, oracle cash, the house revenue, the import rules and the scalar passes are
// tc::uni::apply_import's, per section.)
#if TC_CREDIT
// ---- The credit line (docs/markets.md) --------------------------------------------
// The line a credit import of target L* sets: L' = max(L*, L - f), f = co_free(owner) = row - k*(lock + reserve), so
// never below what the owner's position and quotes could cost. The owner must be set.
TC_FN __int128 credit_target(const MarketState& m, uint64_t target) {
  const __int128 keep = (__int128)m.credit_limit - co_free_of(&m, m.credit_owner);
  return keep > (__int128)target ? keep : (__int128)target;
}
// A credit import's reason, before any change: the import fields as OP_ORACLE_PRICE's (side 0), valid while Open or
// Closed; no credit owner: BAD_ACCOUNT; a line that would take the market's total past the deposits' bound
// (CO_TOTAL_MAX, tc.cuh: the i64 rows' bound, not a credit rule): COLLATERAL_SHORT, as a deposit that would.
TC_FN uint8_t credit_import_reason(const MarketState& m, const Record& r, const TxVector& tx) {
  if (tx.version != VERSION) return BAD_VERSION;
  if (tx.flags || tx.account || tx.price || tx.qty || tx.pad || tx.nonce || tx.reserved[1] || tx.reserved[2])
    return BAD_FORMAT;
  if (tx.market != m.market) return BAD_MARKET;
  if (tx.side) return BAD_SIDE;
  if (r.phase == PHASE_FINAL) return MARKET_CLOSED;
  if (m.credit_owner == CREDIT_NONE || m.credit_owner >= ACCOUNTS) return BAD_ACCOUNT;
  const __int128 next = credit_target(m, tx.reserved[0]);
  if (next > (__int128)CO_TOTAL_MAX ||
      (__int128)m.total_collateral + next - (__int128)m.credit_limit > (__int128)CO_TOTAL_MAX) return COLLATERAL_SHORT;
  return OK;
}
// The import's effect (its reason OK): row_owner and total_collateral move by L' - L; credit_limit = L'. Returns L'.
TC_FN uint64_t credit_apply(MarketState& m, uint64_t target) {
  const uint64_t next = uint64_t(credit_target(m, target)), was = m.credit_limit;
  m.accounts[m.credit_owner].collateral += int64_t(next) - int64_t(was);   // both <= CO_TOTAL_MAX (2^62)
  m.total_collateral = m.total_collateral + next - was;
  m.credit_limit = next;
  return next;
}
#if !TC_RANGES
#include "credit_settle.cuh"
#endif
// finish_event (format B) with an amount in the outcome: `amount` low 32 bits in fills, high 32 bits in filled (a
// settlement's D, section 2.5; no fill records: the leaf hashes the head only). With amount 0 it is finish_event.
static __device__ __noinline__ void finish_credit_event(MarketState& m, uint8_t reason, uint32_t rested,
                                                        uint64_t notional, uint64_t amount, Outcome& out,
                                                        const uint8_t* request) {
  out.position = ++m.executed;
  out.status = reason == OK ? STATUS_ACCEPTED : STATUS_REJECTED;
  out.reason = reason;
  out.pad[0] = 0; out.pad[1] = 0;
  out.fills = reason == OK ? uint32_t(amount) : 0;
  out.filled = reason == OK ? uint32_t(amount >> 32) : 0;
  out.rested = reason == OK ? rested : 0;
  out.notional = reason == OK ? notional : 0;
  Sha256 h;
  leaf_begin(&h, request);
  sha_bytes(&h, &out, 32);
  sha_done(&h, out.digest);
}
#endif
#if TC_ORACLE_CASH
// ---- Oracle cash (docs/oracle.md) --------------------------------------------------------
// An oracle payout's reason, before any change: the payee a real account, side 0, the amount > 0; exactly the next
// payout (n - amount == oracle_out) and never more out than ever came in (n <= oracle_in), else ORACLE_OUT_ORDER (a
// replay, a gap or an oracle paying what it never held); a total past the deposits' bound: COLLATERAL_SHORT, as a
// deposit's. Every phase: a payout may come after the market closed or settled.
TC_FN uint8_t oracle_out_reason(const MarketState& m, const TxVector& tx) {
  if (tx.version != VERSION) return BAD_VERSION;
  if (tx.flags || tx.price || tx.qty || tx.pad || tx.nonce || tx.reserved[1] || tx.reserved[2]) return BAD_FORMAT;
  if (tx.market != m.market) return BAD_MARKET;
  if (tx.side) return BAD_SIDE;
  if (tx.account >= ACCOUNTS) return BAD_ACCOUNT;
  const uint64_t amount = tx.reserved[0];
  if (amount == 0) return BAD_QTY;
  if (tx.target < amount || tx.target - amount != m.oracle_out || tx.target > m.oracle_in) return ORACLE_OUT_ORDER;
  if ((unsigned __int128)m.total_collateral + amount > (unsigned __int128)CO_TOTAL_MAX) return COLLATERAL_SHORT;
  return OK;
}
// Its effect (reason OK): the payee's row and the total up by the amount, oracle_out = n.
TC_FN void oracle_out_apply(MarketState& m, const TxVector& tx) {
  m.accounts[tx.account].collateral += int64_t(tx.reserved[0]);
  m.total_collateral += tx.reserved[0];
  m.oracle_out = tx.target;
}
#endif
#if TC_CREDIT && TC_ORACLE_CASH
// ---- The house's revenue (docs/oracle.md) --------------------------------------------------
// What the house maker earned on this market and has not yet moved: the credit owner's own cash (its row less the
// line, which is 0 once the market settled: credit_settle) above its net funding through the bridge (received - sent,
// counted from 0: what it took out beyond what it brought in was its revenue, already gone), never below 0. 0 with no
// credit owner or after a settlement that came up short (its row is 0 then).
TC_FN uint64_t house_revenue(const MarketState& m) {
  if (m.credit_owner == CREDIT_NONE || m.credit_owner >= ACCOUNTS || m.short_d) return 0;
  const Balance& o = m.accounts[m.credit_owner];
  const __int128 funded = (__int128)o.received - (__int128)o.sent;
  const __int128 r = (__int128)o.collateral - (__int128)m.credit_limit - (funded > 0 ? funded : 0);
  return r > 0 ? uint64_t(r) : 0;
}
// Its import's reason, before any change: the fields as an oracle payout's (side 0), the account the credit owner, an
// amount > 0; the market Final and the amount exactly house_revenue (so only a settled market's revenue moves, all of it
// at once, and an import sent again finds 0), n = oracle_in after it, else ORACLE_OUT_ORDER (an oracle cash move out of
// order).
TC_FN uint8_t house_revenue_reason(const MarketState& m, const Record& r, const TxVector& tx) {
  if (tx.version != VERSION) return BAD_VERSION;
  if (tx.flags || tx.price || tx.qty || tx.pad || tx.nonce || tx.reserved[1] || tx.reserved[2]) return BAD_FORMAT;
  if (tx.market != m.market) return BAD_MARKET;
  if (tx.side) return BAD_SIDE;
  if (m.credit_owner == CREDIT_NONE || tx.account != m.credit_owner) return BAD_ACCOUNT;
  const uint64_t amount = tx.reserved[0];
  if (amount == 0) return BAD_QTY;
  if (r.phase != PHASE_FINAL || amount != house_revenue(m) || m.oracle_in + amount < m.oracle_in ||
      tx.target != m.oracle_in + amount) return ORACLE_OUT_ORDER;
  return OK;
}
// Its effect (reason OK): the credit owner's row and the total down by the amount, oracle_in = n.
TC_FN void house_revenue_apply(MarketState& m, const TxVector& tx) {
  m.accounts[m.credit_owner].collateral -= int64_t(tx.reserved[0]);
  m.total_collateral -= tx.reserved[0];
  m.oracle_in = tx.target;
}
#endif
// The rulebook's reason for an import row (settle.cuh import_reason for close and
// settle). OP_ORACLE_PRICE: the same field rules with side 0; valid while Open only.
TC_FN uint8_t chain_import_reason(const MarketState& m, const Record& r, const TxVector& tx) {
#if TC_SPOT
  // A spot market takes no import: no close, no settlement, no oracle price (docs/markets.md
  // section 1: nothing settles or expires). Refused, its position taken, the market Open as before.
  (void)m; (void)r; (void)tx;
  return UNKNOWN_OP;
#endif
#if TC_CREDIT
  if (tx.op == OP_CREDIT) return credit_import_reason(m, r, tx);
#endif
#if TC_ORACLE_CASH
  if (tx.op == OP_ORACLE_OUT) return oracle_out_reason(m, tx);
#endif
#if TC_CREDIT && TC_ORACLE_CASH
  if (tx.op == OP_HOUSE_REVENUE) return house_revenue_reason(m, r, tx);
#endif
  if (tx.op != OP_ORACLE_PRICE) return import_reason(m, r, tx);
  if (tx.version != VERSION) return BAD_VERSION;
  if (tx.flags || tx.account || tx.price || tx.qty || tx.pad || tx.nonce || tx.reserved[1] || tx.reserved[2])
    return BAD_FORMAT;
  if (tx.market != m.market) return BAD_MARKET;
  if (tx.side) return BAD_SIDE;
  if (r.phase != PHASE_OPEN) return MARKET_CLOSED;
  return OK;
}

// ---- Scalar passes (the chain's admission runs on one thread) --------------------------
// Market::empty_book: count the resting orders and lots, then the book as market_init leaves it.
static __device__ __noinline__ void empty_book_scalar(MarketState& m, uint32_t& rested, uint64_t& notional) {
  rested = 0; notional = 0;
  for (uint32_t l = 0; l < 2 * TICKS; ++l) {
    uint32_t steps = 0;
    for (uint32_t at = m.levels[l / TICKS][l % TICKS].head; at != NIL && steps < ORDERS; at = m.orders[at].next, ++steps) {
      ++rested;
      notional += m.orders[at].remaining;
    }
  }
  for (uint32_t l = 0; l < 2 * TICKS; ++l) {
    m.levels[l / TICKS][l % TICKS].head = NIL;
    m.levels[l / TICKS][l % TICKS].tail = NIL;
  }
  for (uint32_t i = 0; i < ORDERS; ++i) {
    Order& o = m.orders[i];
    o.position = 0; o.account = 0; o.remaining = 0; o.prev = NIL;
    o.next = i + 1 < ORDERS ? i + 1 : NIL;
  }
  m.live = 0; m.free_head = 0; m.best_bid = NIL; m.best_ask = NIL;
#if TC_COLLATERAL
  for (uint32_t a = 0; a < ACCOUNTS; ++a) m.agg[a] = {};  // no resting order: every reserve is 0
#endif
#if TC_RANGES
  // No resting order: no reserved premium. The ranges stay until settlement; `ranged` counts them (settle.cuh empty_book).
  __builtin_memset(m.order_range, 0, sizeof(m.order_range));
  uint32_t ranged = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) { m.prem[a] = 0; ranged += rg_flag(&m, a); }
  m.ranged = ranged;
  m.ranged_resting = 0;
#endif
}
// The payout pass, in place: every row its settled amount (Q8), the record written.
static __device__ __noinline__ void settle_scalar(MarketState& m, Record& r, const Terms& t, uint64_t n, uint8_t source,
                                                  uint64_t value) {
  uint64_t s = per_lot(t, value);
#if TC_SPOT
  // A spot market never settles (chain_import_reason refuses every import): no row has a position to pay. The record
  // alone, as written below, should this ever be reached.
#elif TC_COLLATERAL
  // Collateral (spec section 3.6): payout = collateral + net_lots * s, paid into
  // the row's collateral; net_lots = 0; the row keeps its 32-byte form.
#if TC_RANGES
  // Same per-account credit and final pool debit as the cooperative pass.
  __int128 sum = 0;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    const __int128 credit = range_credit(m.accounts[a], m.claims[a], t.k, s);
    sum += credit;
    m.accounts[a].collateral = co_payout_range(m.accounts[a], credit);
    m.accounts[a].net_lots = 0;
    for (auto& c : m.claims[a]) c = {};
    m.prem[a] = 0;
  }
#ifndef TC_BREAK_RANGE_SETTLE_NO_POOL
  credit_pool(m, sum);
#endif
  __builtin_memset(m.pool_slope, 0, sizeof(m.pool_slope));
  m.pool_pay_at_0 = m.pool_e_bound = m.pool_wg_net = 0;
  m.ranged = 0;
  m.ranged_resting = 0;
#else
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    m.accounts[a].collateral = co_payout(m.accounts[a], s);
    m.accounts[a].net_lots = 0;
  }
#endif
#if TC_CREDIT
  credit_settle(m);  // the line repaid from the owner's payout, or the shortfall D and R (section 2.5)
#endif
#else
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    U128 v = settled_amount(m.accounts[a], t.k, s);
    uint64_t* row = reinterpret_cast<uint64_t*>(&m.accounts[a]);
    row[0] = v.lo;
    row[1] = v.hi;
  }
#endif
  r.n = n; r.value = value; r.k = t.k; r.s = s;
  r.phase = PHASE_FINAL; r.source = source;
  for (int i = 0; i < 6; ++i) r.pad[i] = 0;
}

// The settled leaves' fold. K peaks hold 2^K - 1 leaves and merkle::transcript_append refuses past them: until
// 1 December this was a 12-peak fold whose refusal was ignored, so at 131,072 accounts (8,192 leaves) a Final
// market's root bound only the first 4,095 leaves (accounts 0 to 65,519; found on the cards by the checkpoint
// recovery's host model, docs/runtime.md). Now the fold is sized for every leaf and a refusal fails
// the root (the commitment then fails: nothing is certified over a short tree).
constexpr uint32_t fold_peaks(uint32_t leaves) {
  uint32_t k = 1;
  while ((uint64_t(1) << k) - 1 < leaves) ++k;
  return k;
}
constexpr uint32_t SETTLED_PEAKS = fold_peaks(ACCOUNT_LEAVES);
static_assert((uint64_t(1) << SETTLED_PEAKS) - 1 >= ACCOUNT_LEAVES, "the settled fold holds every account leaf");
using SettledFold = merkle::Accumulator<SETTLED_PEAKS>;
static __device__ __noinline__ bool fold_append(SettledFold& fold, const uint8_t* leaf) {
  return merkle::transcript_append(fold, leaf);
}
static __device__ __noinline__ void fold_tree(const SettledFold& fold, uint8_t* out) {
  merkle::transcript_tree(fold, out);
}
// final_root (section 7) on one thread: the settled leaves' tree, then final_hash. False (out zero) if the fold
// refused a leaf.
static __device__ __noinline__ bool final_root_scalar(const MarketState& m, const Record& r, uint8_t* out) {
  uint8_t leaf[32], tree[32];
  SettledFold fold;
  merkle::transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_LEAVES; ++g) {
    rows_leaf(m, SETTLED_LEAF, g, leaf);
    if (!fold_append(fold, leaf)) { for (int i = 0; i < 32; ++i) out[i] = 0; return false; }
  }
  fold_tree(fold, tree);
  final_hash(m, r, tree, out);
  return true;
}
// The market's root in its phase. `market` holds the open (format 2, or with slots
// the slot layer's) market root of this state on entry and the phase's root on
// return: unchanged while Open; closed_root over it once Closed; final_root once Final.
// False when the final root could not be computed (its fold refused a leaf).
static __device__ __noinline__ bool phase_market_root(const MarketState& m, const Record& r, uint8_t* market) {
  if (r.phase == PHASE_CLOSED) closed_hash(market, r.n, market);
  else if (r.phase == PHASE_FINAL) return final_root_scalar(m, r, market);
  return true;
}
// A trade or cancel once the market is Closed or Final: rejected with the chain's
// own validation reason, else MARKET_CLOSED; it takes its position (section 5).
#if TC_FORMAT_B
static __device__ __noinline__ void refuse_closed(MarketState& m, const TxVector& tx, Outcome& out, const uint8_t* request) {
  uint8_t reason = chain_reason(&m, &tx);
  finish_event(m, tx, reason == OK ? MARKET_CLOSED : reason, 0, 0, out, request);
}
#if TC_CREDIT
// The credit owner's limit order while it borrows (docs/markets.md): refused with the
// chain's own validation reason, else CREDIT_OWNER; it takes its position, as refuse_closed's. Admission refuses it
// (auth::apply_with), from the request and the line alone, before any execution path sees it; its cancels pass.
TC_FN bool credit_refuses(const MarketState& m, const TxVector& tx) {
  return tx.op == OP_LIMIT && credit_borrows(&m, tx.account);
}
static __device__ __noinline__ void refuse_credit(MarketState& m, const TxVector& tx, Outcome& out, const uint8_t* request) {
  uint8_t reason = chain_reason(&m, &tx);
  finish_event(m, tx, reason == OK ? CREDIT_OWNER : reason, 0, 0, out, request);
}
#endif
// Format B: the phase roots bind `events`, the event root of the state's node.
static __device__ __noinline__ bool final_root_scalar_b(const MarketState& m, const Record& r, const uint8_t* events,
                                                        uint8_t* out) {
  uint8_t leaf[32], tree[32];
  SettledFold fold;
  merkle::transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_LEAVES; ++g) {
    rows_leaf(m, SETTLED_LEAF, g, leaf);
    if (!fold_append(fold, leaf)) { for (int i = 0; i < 32; ++i) out[i] = 0; return false; }
  }
  fold_tree(fold, tree);
  final_hash_b(m, r, events, tree, out);
  return true;
}
static __device__ __noinline__ bool phase_market_root_b(const MarketState& m, const Record& r, const uint8_t* events,
                                                        uint8_t* market) {
  if (r.phase == PHASE_CLOSED) closed_hash_b(market, r.n, events, market);
  else if (r.phase == PHASE_FINAL) return final_root_scalar_b(m, r, events, market);
  return true;
}
#else
static __device__ __noinline__ void refuse_closed(MarketState& m, const TxVector& tx, Outcome& out) {
  uint8_t reason = chain_reason(&m, &tx);
  finish_event(m, tx, reason == OK ? MARKET_CLOSED : reason, 0, 0, out);
}
#endif
#endif  // !TC_UNIFIED
#if TC_HELD_IMPORT_WORK && !TC_SETTLEMENT
#error "TC_HELD_IMPORT_WORK needs TC_SETTLEMENT"
#endif
#if TC_LIST_REPLAY && !TC_LIST_STREAM
#error "TC_LIST_REPLAY needs TC_LIST_STREAM"
#endif
#if TC_LIST_STREAM
#if TC_NODE_TIME
#error "TC_LIST_STREAM with TC_NODE_TIME is not built: the carry rule would treat a list row as a due import (section 8.2 exempts it)"
#endif
// ---- The list stream (docs/oracle.md)
// A reserved market id ("LIST") running the same consensus, with no book: it admits
// list rows only. A list row is an import (kind 7) of LIST_BYTES: the auth header,
// a 96-byte body (the 64-byte transaction vector, then prev) and a zero signature
// length. The vector: version, op OP_LIST, side 0, flags 0, market LIST_STREAM,
// the batch digest's first 24 bytes in bytes 8..32, target = the sequence,
// reserved[0] = the digest's last 8 bytes, reserved[1] = the byte count,
// reserved[2] = 0. The card compares the digest with its ring; it never sees the batch.
constexpr uint32_t LIST_STREAM = 0x4C495354u;
constexpr uint8_t OP_LIST = 6;
constexpr uint32_t LIST_BYTES = 104 + 96 + 2;
// PARAMETER, test value (section 8.2): the largest batch a row may name.
constexpr uint64_t LIST_BATCH_BYTES = 16384;
// Byte i of a list row body's digest (the vector holds it in two pieces).
TC_FN uint8_t list_digest_byte(const uint8_t* body, uint32_t i) { return i < 24 ? body[8 + i] : body[40 + i - 24]; }
TC_FN bool is_list(const uint8_t* bytes, uint32_t length) { return length == LIST_BYTES && is_import(bytes, length); }
// The form: header as an import's (market, then zero account, nonce, session; body
// 96), body fields, the byte count in [1, LIST_BATCH_BYTES], zero signature length.
TC_FN bool parse_list(const uint8_t* bytes, uint32_t length) {
  if (!is_list(bytes, length)) return false;
  if (le32(bytes + 72) || le32(bytes + 76) || le64(bytes + 80) || le64(bytes + 88) || le32(bytes + 96) != 96 ||
      le32(bytes + 100) || bytes[200] || bytes[201])
    return false;
  const uint8_t* b = bytes + 104;
  if (b[0] != VERSION || b[1] != OP_LIST || b[2] || b[3]) return false;
  if (le32(b + 4) != LIST_STREAM || le32(bytes + 68) != LIST_STREAM) return false;
  const uint64_t count = le64(b + 48);
  return count >= 1 && count <= LIST_BATCH_BYTES && !le64(b + 56);
}
// The ring's newest row for (LIST_STREAM, OP_LIST, seq): the same byte count and
// digest = MATCH; another = MISMATCH; none = ABSENT (hold, no vote).
static __device__ __noinline__ RingCheck ring_check_list(const Ring* ring, uint64_t seq, uint64_t count,
                                                         const uint8_t* body) {
  if (!ring) return RING_ABSENT;
  const volatile Ring* r = ring;
  uint64_t published = r->published;
  __threadfence();
  uint64_t first = published > RING_ROWS ? published - RING_ROWS : 0;
  for (uint64_t i = published; i > first; --i) {  // newest first
    const volatile RingRow& row = r->rows[(i - 1) % RING_ROWS];
    if (row.market != LIST_STREAM || row.op != OP_LIST || row.n != seq) continue;
    bool same = row.value == count;
    for (uint32_t k = 0; k < 32; ++k) same = same && row.reserved[k] == list_digest_byte(body, k);
    return same ? RING_MATCH : RING_MISMATCH;
  }
  return RING_ABSENT;
}
// The leader's list request, from its ring row and its state's last digest.
static __device__ __noinline__ uint32_t list_request(uint8_t* out, const uint8_t* genesis, const RingRow& row,
                                                     const uint8_t* prev) {
  for (unsigned i = 0; i < LIST_BYTES; ++i) out[i] = 0;
  for (unsigned i = 0; i < 32; ++i) { out[i] = AUTH_DOMAIN[i]; out[32 + i] = genesis[i]; }
  put_le_bytes(out + 64, IMPORT_KIND, 4); put_le_bytes(out + 68, LIST_STREAM, 4); put_le_bytes(out + 96, 96, 4);
  uint8_t* b = out + 104;
  b[0] = VERSION; b[1] = OP_LIST;
  put_le_bytes(b + 4, LIST_STREAM, 4);
  for (unsigned i = 0; i < 24; ++i) b[8 + i] = row.reserved[i];
  put_le_bytes(b + 32, row.n, 8);
  for (unsigned i = 0; i < 8; ++i) b[40 + i] = row.reserved[24 + i];
  put_le_bytes(b + 48, row.value, 8);
  for (unsigned i = 0; i < 32; ++i) b[64 + i] = prev[i];
  return LIST_BYTES;
}
#endif
}  // namespace tc::settle
