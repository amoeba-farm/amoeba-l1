// The admission of an import row (docs/oracle.md), built
// only with -DTC_SETTLEMENT=1. Included by kernels/protocol/auth.cuh between its
// namespace blocks, before apply_with, which hands every import request here.
//
// An import is a row of the market's own stream: it takes a position, its outcome
// joins the stream digest (settle::finish_event, as tc::apply_event forms it) and
// its transcript leaf joins the history, like any request. What differs: nothing
// signs it and no nonce orders it; a validator admits it only when its own
// checked-value ring holds the same row (Q2). A replay (ring_mode RECORDED)
// applies the recorded row.
#pragma once

namespace tc::auth {
// Admission results of an import that are not in auth::Admission's list (kept
// unchanged with the switch on). IMPORT_WAITING: the ring holds no row for it
// yet: no position, nothing changed, the node is not voted for (not refused).
constexpr Admission IMPORT_WAITING = Admission(32);

#if TC_LIST_STREAM && !TC_UNIFIED
// A list row (docs/oracle.md),
// on the LIST_STREAM market only. Refused (MALFORMED: the node is not voted for):
// a bad form, a sequence other than the state's + 1, a prev other than the state's
// last digest, a ring row for that sequence with another digest. Held
// (IMPORT_WAITING): no ring row for that sequence yet. Nothing about the batch is
// read. A replay (RING_RECORDED) applies the recorded row.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_list(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                    uint32_t length, Result& result) {
  result = {};
  if (!settle::parse_list(bytes, length)) return MALFORMED;
  if (!equal(bytes + 32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;
  if (s.market.market != settle::LIST_STREAM) return WRONG_MARKET;
  if (!consistent(s)) return CORRUPT_STATE;
  const uint8_t* body = bytes + 104;
  const uint64_t seq = settle::le64(body + 32), count = settle::le64(body + 48);
#if TC_LIST_REPLAY
  // Section 9.9: while this validator replays its own journal (the ring's
  // list_replay word), the recorded row is applied as recorded, as with
  // RING_RECORDED: the ring holds 16 rows and the journal any number. The
  // sequence and prev rules below hold all the same.
#ifdef TC_BREAK_LIST_REPLAY_LIVE
  const bool replaying = s.ring != nullptr;
#elif defined(TC_BREAK_LIST_REPLAY)
  const bool replaying = false;
#else
  const bool replaying = s.ring && static_cast<const volatile settle::Ring*>(s.ring)->list_replay == 1;
#endif
#ifdef TC_BREAK_LIST_REPLAY_CHAIN
  if (!replaying) {
#endif
#endif
#ifndef TC_BREAK_LIST_SEQ
  if (seq != s.settle.list_seq + 1) return MALFORMED;
#endif
#ifndef TC_BREAK_LIST_PREV
  for (uint32_t i = 0; i < 32; ++i) if (body[64 + i] != s.settle.list_digest[i]) return MALFORMED;
#endif
#if TC_LIST_REPLAY && defined(TC_BREAK_LIST_REPLAY_CHAIN)
  }
#endif
#ifndef TC_BREAK_LIST_RING
#if TC_LIST_REPLAY
  if (s.ring_mode != settle::RING_RECORDED && !replaying) {
#else
  if (s.ring_mode != settle::RING_RECORDED) {
#endif
    auto check = settle::ring_check_list(s.ring, seq, count, body);
    if (check == settle::RING_ABSENT) return IMPORT_WAITING;
    if (check != settle::RING_MATCH) return MALFORMED;
  }
#endif
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  // The request's id over the header and the whole body (the digest and prev).
  uint8_t id[32];
  {
    Sha256 h; sha_init(&h);
    slots::domain_hash(h, "amoeba/tensor/request/v1");
    slots::sha_bytes(&h, bytes, 104 + 96);
    slots::sha_done(&h, id);
  }
  // The vector as parse_import decodes one: its 64 bytes carry the digest, so the
  // stream digest commits to it.
  TxVector tx = {};
  tx.version = body[0]; tx.op = body[1]; tx.side = body[2]; tx.flags = body[3];
  tx.market = settle::le32(body + 4); tx.account = settle::le32(body + 8); tx.price = settle::le32(body + 12);
  tx.qty = settle::le32(body + 16); tx.pad = settle::le32(body + 20);
  tx.nonce = settle::le64(body + 24); tx.target = settle::le64(body + 32);
  for (unsigned i = 0; i < 3; ++i) tx.reserved[i] = settle::le64(body + 40 + 8 * i);
#if TC_FORMAT_B
  settle::finish_event(s.market, tx, OK, 0, 0, result.trade, id);
#else
  settle::finish_event(s.market, tx, OK, 0, 0, result.trade);
#endif
  s.settle.list_seq = seq;
  for (uint32_t i = 0; i < 32; ++i) s.settle.list_digest[i] = settle::list_digest_byte(body, i);
  merkle::kept_reset(s.kept);
#if TC_MAKER_SLOTS
  slots::bank_kept_reset(s.bank_kept);
#endif
  result.kind = settle::IMPORT_KIND;
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position - 1) % H];
  saved = {}; saved.account = 0; saved.root = 2; saved.session = 0; saved.nonce = seq;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
#endif
#if TC_UNIFIED
// The unified engine's imports (the unified contract sections 4 and 14.7): every op
// (CLOSE, SETTLE, ORACLE_PRICE, CREDIT, ORACLE_OUT, HOUSE_REVENUE, LIST, RETIRE, ROLL) is tc::uni::apply_import's, on the
// section its market names (LIST: the new id). Admitted as today's: the form, the chain, then this validator's ring
// holding exactly the row (ring_check_unified: every field of the body, keyed (market, op, n)); HOUSE_REVENUE is
// ringless (its amount is the card's own). A replay (RING_RECORDED) applies the recorded row. A unified chain is never
// the list stream.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_import(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                      uint32_t length, Result& result, Scratch& scratch) {
  (void)scratch;
  result = {};
#if TC_LIST_STREAM
  if (settle::is_list(bytes, length)) return WRONG_MARKET;
#endif
  TxVector tx; uint32_t market = 0;
  if (!settle::parse_import(bytes, length, tx, market)) return MALFORMED;
  if (!equal(bytes + 32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;
  // An import that would write a row at or past the roots (a LIST's credit owner, an ORACLE_OUT's payee, a spot house's
  // HOUSE_LINE): refused, no position, as MOVE's destination (contract 14.8): no opening carries such a row or owner
  // (contract 19).
  // (TC_BREAK_UNIFIED_IMPORT_ROOTS: left out; pinned/sink/tests/unified_import_test.cc must catch it.)
#ifndef TC_BREAK_UNIFIED_IMPORT_ROOTS
  if (((tx.op == uni::IMP_LIST && tx.account != uni::CREDIT_NONE) || tx.op == uni::IMP_ORACLE_OUT) && tx.account >= R)
    return MALFORMED;
#if TC_UNIFIED_SPOT_HOUSE
  // The spot house a HOUSE_LINE binds (contract 21.3): a row like a LIST's credit owner, so below the roots too.
  if (tx.op == uni::IMP_HOUSE_LINE && tx.account >= R) return MALFORMED;
#endif
#endif
  if (!consistent(s)) return CORRUPT_STATE;
  if (s.ring_mode != settle::RING_RECORDED && tx.op != settle::OP_HOUSE_REVENUE) {
    const auto check = settle::ring_check_unified(s.ring, tx);
    if (check == settle::RING_ABSENT) return IMPORT_WAITING;
    if (check != settle::RING_MATCH) return MALFORMED;  // another row than this validator's: refused
  }
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
  uint8_t id[32];
  {
    Sha256 h; sha_init(&h);
    slots::domain_hash(h, "amoeba/tensor/request/v1");
    slots::sha_bytes(&h, bytes, 104 + 64);
    slots::sha_done(&h, id);
  }
  uni::apply_import(&s.market, &tx, &result.trade, id, unified_marks(s));
  result.kind = settle::IMPORT_KIND;
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position - 1) % H];
  saved = {}; saved.account = 0; saved.root = 2; saved.session = 0; saved.nonce = tx.target;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
#else
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply_import(State<R,S,H>& s, const Genesis<R>& genesis, const uint8_t* bytes,
                                                      uint32_t length, Result& result, Scratch& scratch) {
  (void)scratch;
#if TC_SPOT && !defined(TC_BREAK_SPOT_IMPORT)
  // A spot market takes no import (list rows included): refused first, no position, nothing changed
  // (pinned/sink/tests/spot_import_test.cc).
  (void)s; (void)genesis; (void)bytes; (void)length;
  result = {};
  return WRONG_MARKET;
#endif
#if TC_LIST_STREAM
  if (settle::is_list(bytes, length)) return apply_list(s, genesis, bytes, length, result);
#endif
  result = {};
  TxVector tx; uint32_t market = 0;
  if (!settle::parse_import(bytes, length, tx, market)) return MALFORMED;
  if (!equal(bytes + 32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;
  if (market != s.market.market) return WRONG_MARKET;
#if TC_LIST_STREAM
  if (market == settle::LIST_STREAM) return WRONG_MARKET;  // the list stream takes list rows only
#endif
  if (!consistent(s)) return CORRUPT_STATE;
  if (!settle::terms_valid(s.settle.terms)) return CORRUPT_STATE;
#if TC_CREDIT && TC_ORACLE_CASH
  // The house's revenue (settle/chain.cuh OP_HOUSE_REVENUE): no ring row; its amount is checked against this state.
  const bool ringless = tx.op == settle::OP_HOUSE_REVENUE;
#else
  const bool ringless = false;
#endif
  if (s.ring_mode != settle::RING_RECORDED && !ringless) {
    auto check = settle::ring_check(s.ring, market, tx.op, tx.target, settle::row_value(tx), settle::row_source(tx),
                                    tx.account);
    if (check == settle::RING_ABSENT) return IMPORT_WAITING;
    if (check != settle::RING_MATCH) return MALFORMED;  // another row than this validator's: refused
  }
#if TC_MAKER_SLOTS
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  // The request's id, as apply_with forms it (the signed part is the whole header and row).
  uint8_t id[32];
  {
    Sha256 h; sha_init(&h);
    slots::domain_hash(h, "amoeba/tensor/request/v1");
    slots::sha_bytes(&h, bytes, 104 + 64);
    slots::sha_done(&h, id);
  }
  uint8_t reason = settle::chain_import_reason(s.market, s.settle.record, tx);
#if TC_WORM_GUARD
  // The oracle mark (worm.cuh Mark): only a newer oracle position replaces it, so an older checked row still in a
  // ring (any client may send its import) cannot take the mark back.
  if (reason == OK && tx.op == settle::OP_ORACLE_PRICE && s.worm.mark.present && tx.target <= s.worm.mark.n)
    reason = worm::MARK_NOT_NEWER;
#endif
#if TC_WORM_VM
  // Worm VM v2's certified mark (plan, step 3: the accepted import's Mark, wired apart from the guard): the same rule,
  // on the v2 state's own oracle position. 17 is the guard's MARK_NOT_NEWER (tc.cuh's reason list).
  if (reason == OK && tx.op == settle::OP_ORACLE_PRICE && s.worm_vm_mark_n && tx.target <= s.worm_vm_mark_n)
    reason = 17;
#endif
  uint32_t rested = 0; uint64_t notional = 0;
#if TC_CREDIT
  // A settlement's shortfall D in its outcome (fills low, filled high: docs/markets.md).
  uint64_t amount = 0;
  if (reason == OK && tx.op == settle::OP_CREDIT) {
    // The credit import (section 2.2): the line moves to L' and the outcome's notional is L' (what the pool reads as
    // lent). The rows and the total move; the book does not.
    notional = settle::credit_apply(s.market, tx.reserved[0]);
  } else
#endif
#if TC_ORACLE_CASH
  if (reason == OK && tx.op == settle::OP_ORACLE_OUT) {
    // The oracle's payout (docs/oracle.md): the payee's row and the total up by the amount,
    // oracle_out = n; the outcome's notional is the amount. The book does not move.
    settle::oracle_out_apply(s.market, tx);
    notional = tx.reserved[0];
  } else
#endif
#if TC_CREDIT && TC_ORACLE_CASH
  if (reason == OK && tx.op == settle::OP_HOUSE_REVENUE) {
    // The house's revenue (docs/oracle.md): the credit owner's row and the total down by the amount,
    // oracle_in = n; the outcome's notional is the amount. The book does not move.
    settle::house_revenue_apply(s.market, tx);
    notional = tx.reserved[0];
  } else
#endif
  if (reason == OK) {
    if (tx.op == settle::OP_CLOSE || tx.op == settle::OP_SETTLE) {
      settle::empty_book_scalar(s.market, rested, notional);
#if TC_MAKER_SLOTS
      // The bank's records of the withdrawn slot quotes go with them.
      for (uint32_t i = 0; i < slots::SLOT_BANK; ++i) s.bank.slots[i].nquotes = 0;
#endif
      if (tx.op == settle::OP_CLOSE) { s.settle.record.n = tx.target; s.settle.record.phase = settle::PHASE_CLOSED; }
      else settle::settle_scalar(s.market, s.settle.record, s.settle.terms, tx.target, tx.side, tx.reserved[0]);
#if TC_CREDIT
      if (tx.op == settle::OP_SETTLE) amount = s.market.short_d;
#endif
    }
#if TC_WORM_VM
    else if (tx.op == settle::OP_ORACLE_PRICE) {
      // The v2 bank's mark (a tick: coreb's domain check refuses a tick of 0 or 1023 at the next WORM_TICK, so a mark
      // there never prices a fill) and its oracle position; the outcome's notional carries the tick.
      s.worm_vm_mark_n = tx.target;
      tc_worm::coreb::set_mark(s.worm_vm, uint16_t(settle::oracle_tick(s.settle.terms, tx.reserved[0])), true);
      notional = settle::oracle_tick(s.settle.terms, tx.reserved[0]);
#if TC_WORM_GUARD
      // The guard's mark too, as its own branch below sets it.
      worm::Table& t = s.worm;
      t.mark = {};
      t.mark.n = tx.target; t.mark.position = s.market.executed + 1;
      t.mark.tick = uint16_t(settle::oracle_tick(s.settle.terms, tx.reserved[0])); t.mark.present = 1;
      worm::mark_changed(t);
#endif
    }
#elif TC_WORM_GUARD && !TC_MAKER_SLOTS
    else if (tx.op == settle::OP_ORACLE_PRICE) {
      // The worm guard's oracle mark (worm.cuh Mark, reference): the tick, its oracle position and this event's
      // position; the table's digest moves with it. The outcome's notional carries the tick.
      worm::Table& t = s.worm;
      t.mark = {};
      t.mark.n = tx.target; t.mark.position = s.market.executed + 1;
      t.mark.tick = uint16_t(settle::oracle_tick(s.settle.terms, tx.reserved[0])); t.mark.present = 1;
      worm::mark_changed(t);
      notional = t.mark.tick;
    }
#endif
#if TC_MAKER_SLOTS
    else {
      // OP_ORACLE_PRICE: the bank's oracle reference (slots::oracle_reference). The
      // next placement point re-guards every resting slot quote against it before
      // any outside request runs (the import ends its node; spec 2 section 2.3).
      s.bank.oracle = slots::OptPrice{uint16_t(settle::oracle_tick(s.settle.terms, tx.reserved[0])), 1};
#if TC_NODE_TIME
      s.settle.price_n = tx.target;  // the carry rule's price position (not committed)
#endif
    }
#endif
  }
#if TC_CREDIT
  settle::finish_credit_event(s.market, reason, rested, notional, amount, result.trade, id);  // finish_event's leaf
#elif TC_FORMAT_B
  settle::finish_event(s.market, tx, reason, rested, notional, result.trade, id);  // the row's leaf (plan I16)
#else
  settle::finish_event(s.market, tx, reason, rested, notional, result.trade);
#endif
  merkle::kept_reset(s.kept);  // the trees no longer describe the market
#if TC_MAKER_SLOTS
  slots::bank_kept_reset(s.bank_kept);  // nor the bank (its records and oracle field changed)
#endif
  result.kind = settle::IMPORT_KIND;
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position - 1) % H];
  // root 2: neither a root nor a session request, so no retry ever matches it.
  saved = {}; saved.account = 0; saved.root = 2; saved.session = 0; saved.nonce = tx.target;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
#endif  // TC_UNIFIED
}  // namespace tc::auth
