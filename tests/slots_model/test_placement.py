"""Placement NODE_END_V1, the section's structure, quote ids and the book (spec 2 sections 2 and 4)."""
import struct
import unittest

from slots_model import reference as R
from slots_model.fixtures import (MODEL_A, book_state, cancel, configure, entry, guard, limit, point, slot_orders,
                                  warm)
from slots_model.reference import ASK, BID, Entry, NodeInvalid, Rules


def two_slots(g0=None, g1=None, **kw):
    s = book_state(**kw)
    configure(s, 0, 3, g0)
    configure(s, 1, 4, g1)
    return warm(s)


class Passes(unittest.TestCase):
    def test_three_passes_one_snapshot_ascending(self):
        s = two_slots()
        s, res = point(s, [entry(s, 0, bids=((503, 1),), asks=((507, 1),)),
                           entry(s, 1, bids=((502, 2),), asks=((508, 2),))])
        self.assertEqual([c[0] for c in res.changed], [0, 1])
        self.assertEqual(slot_orders(s), [(BID, 502, 2), (BID, 503, 1), (ASK, 507, 1), (ASK, 508, 2)])
        self.assertTrue(R.valid_book_structure(s))

    def test_two_slots_crossing_lower_number_wins(self):
        s = two_slots()
        # slot 0 bids 506; slot 1 asks 506 (crosses) and 507 (does not)
        s, res = point(s, [entry(s, 0, bids=((506, 1),)), entry(s, 1, asks=((506, 1), (507, 1)))])
        self.assertEqual(slot_orders(s), [(BID, 506, 1), (ASK, 507, 1)])
        self.assertEqual(len(res.changed[1][5]), 1)
        # reversed numbers: slot 0 asks 506 wins over slot 1's bid
        s = two_slots()
        s, _ = point(s, [entry(s, 0, asks=((506, 1),)), entry(s, 1, bids=((506, 1), (505, 1)))])
        self.assertEqual(slot_orders(s), [(BID, 505, 1), (ASK, 506, 1)])

    def test_withdraw_before_place_frees_crossing_level(self):
        """Pass 1 withdraws every changed slot before pass 2 places: slot 1 can take a
        price slot 0 is leaving at the same point."""
        s = two_slots()
        s, _ = point(s, [entry(s, 1, asks=((506, 1),))])
        s, _ = point(s, [entry(s, 0, bids=((506, 1),)), entry(s, 1, asks=((507, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 506, 1), (ASK, 507, 1)])

    def test_unchanged_set_keeps_fifo_place(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        limit(s, 9, BID, 500, 1)
        level_before = [o[:] for o in s.market.book[(BID, 500)]]
        s, res = point(s, [entry(s, 0, bids=((500, 2),), output_seq=2)])   # same set again
        self.assertEqual(res.changed, [])
        self.assertEqual(s.market.book[(BID, 500)], level_before)
        self.assertEqual(s.bank.slots[0].generation, 1)

    def test_changed_set_replaced_whole(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, bids=((500, 2), (499, 1)))])
        gen = s.bank.slots[0].generation
        old_ids = [q[0] for q in s.bank.slots[0].quotes]
        s, res = point(s, [entry(s, 0, bids=((500, 2), (498, 1)))])        # one level differs
        self.assertEqual(res.changed[0][4], old_ids)
        self.assertEqual(s.bank.slots[0].generation, gen + 1)
        self.assertEqual(slot_orders(s), [(BID, 498, 1), (BID, 500, 2)])
        self.assertEqual(s.market.book[(BID, 500)][-1][0] & R.SLOT_BIT, R.SLOT_BIT)  # back of the level

    def test_level_difference_alone_is_a_change(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        s, res = point(s, [entry(s, 0, bids=((0, 0), (500, 2)))])
        self.assertEqual(len(res.changed), 1)

    def test_partly_filled_resting_stands_without_entry(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, asks=((509, 5),))])
        limit(s, 9, BID, 509, 2)          # fills 2 of the slot's 5
        self.assertEqual(slot_orders(s), [(ASK, 509, 3)])
        s, res = point(s)                 # re-guarded at remaining 3: unchanged
        self.assertEqual(res.changed, [])
        s, res = point(s, [entry(s, 0, asks=((509, 5),))])   # same output again: refilled at back
        self.assertEqual(slot_orders(s), [(ASK, 509, 5)])
        self.assertEqual(len(res.changed), 1)

    def test_fills_against_slot_quotes_are_ordinary(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, asks=((509, 2),))])
        o = limit(s, 9, BID, 509, 3)
        self.assertEqual((o.fills, o.filled, o.rested), (1, 2, 1))
        self.assertEqual(s.market.balances[3], [-2, 2 * 509])
        self.assertEqual(s.market.balances[9], [2, -2 * 509])
        self.assertEqual(s.bank.slots[0].quotes, [])     # filled out: record removed
        self.assertEqual(s.bank.last_fill, 509)
        self.assertTrue(R.valid_book_structure(s))

    def test_post_only_against_outside_book(self):
        s = two_slots()
        s, res = point(s, [entry(s, 0, bids=((510, 1), (509, 1)), asks=((500, 1), (511, 1)))])
        # ask 500 crosses the outside bid; bid 510 the outside ask (a 509 ask would cross the slot's own bid)
        self.assertEqual(slot_orders(s), [(BID, 509, 1), (ASK, 511, 1)])
        self.assertEqual(s.market.balances, {})          # never matched at placement

    def test_post_only_against_own_earlier_quote(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, bids=((506, 1),), asks=((506, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 506, 1)])

    def test_capacity(self):
        s = two_slots(capacity=4)    # 2 outside orders: 2 free entries
        s, res = point(s, [entry(s, 0, bids=((503, 1),), asks=((507, 1), (508, 1))),
                           entry(s, 1, bids=((502, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 503, 1), (ASK, 507, 1)])
        self.assertEqual(s.bank.slots[0].capacity, 1)
        self.assertEqual(s.bank.slots[1].capacity, 1)
        self.assertEqual(s.bank.slots[1].quotes, [])
        o = limit(s, 9, BID, 400, 1)
        self.assertEqual(o.reason, R.REMAINDER_DROPPED)

    def test_withdraw_frees_capacity_for_a_later_slot(self):
        s = two_slots(capacity=3)
        s, _ = point(s, [entry(s, 0, bids=((503, 1),))])
        s, _ = point(s, [entry(s, 0, withdraw=True), entry(s, 1, bids=((502, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 502, 1)])

    def test_failing_only_section_leaves_book_unchanged(self):
        s = two_slots()
        before = R.encode_state(s)
        s2, _ = point(s, [entry(s, 0, bids=((300, 1), (501, 0)), asks=((505, 10**6),)),
                          entry(s, 1, bids=((510, 1),), levels=1)])
        self.assertEqual(s2.market.book, s.market.book)
        self.assertEqual(R.encode_state(s), before)          # input state untouched

    def test_quote_limit_full_section(self):
        """256 slots, 8 levels a side each: the section at its byte bound."""
        s = book_state(bids=((1, 100, 1),), asks=((2, 900, 1),))
        g = guard(levels_max=8, band=1023, jump_bound=1023, position_limit=2**32 - 1, max_size=2**32 - 1)
        for slot in range(R.SLOT_BANK):
            configure(s, slot, slot % R.ACCOUNTS, g)
        s = warm(s)
        entries = [entry(s, k, bids=tuple((499 - j, 1) for j in range(8)), asks=tuple((501 + j, 1) for j in range(8)))
                   for k in range(R.SLOT_BANK)]
        raw = R.encode_section(entries)
        self.assertEqual(len(raw), R.SECTION_MAX_BYTES)
        s2, res = R.slot_epilogue(s, raw)
        # ORDERS = 4096 entries, two held by outside orders: the last slot's last two asks have none
        self.assertEqual(len(slot_orders(s2)), R.ORDERS - 2)
        self.assertEqual([r.capacity for r in s2.bank.slots].count(1), 1)
        self.assertEqual(s2.bank.slots[255].capacity, 1)
        self.assertTrue(R.valid_book_structure(s2))
        # one byte more is over the bound
        with self.assertRaises(NodeInvalid):
            R.slot_epilogue(s, raw + b"\0")

    def test_quote_ids(self):
        i = R.quote_id(255, 2**51 + 5, ASK, 7)
        self.assertEqual(i >> 63, 1)
        self.assertEqual(R.quote_slot(i), 255)
        self.assertEqual((i >> 4) & (2**51 - 1), 5)
        self.assertEqual(i & 0xF, 15)
        self.assertEqual(R.quote_id(0, 1, BID, 0), (1 << 63) | (1 << 4))

    def test_outside_cancel_of_slot_quote_refused(self):
        s = two_slots()
        s, _ = point(s, [entry(s, 0, bids=((500, 1),))])
        qid = s.bank.slots[0].quotes[0][0]
        o = cancel(s, 3, BID, 500, qid)            # even by the owner
        self.assertEqual((o.status, o.reason), (R.STATUS_REJECTED, R.SLOT_QUOTE))
        self.assertEqual(slot_orders(s), [(BID, 500, 1)])

    def test_valid_book_structure_rules(self):
        s = two_slots()
        limit(s, 1, BID, 500, 1)
        s, _ = point(s, [entry(s, 0, bids=((500, 1),))])
        self.assertTrue(R.valid_book_structure(s))
        swapped = s.copy()
        lv = swapped.market.book[(BID, 500)]
        lv.insert(0, lv.pop())                    # slot quote first: slot orders skip the FIFO test
        self.assertTrue(R.valid_book_structure(swapped))
        for name, mutate in (
            ("record missing", lambda t: t.bank.slots[0].quotes.clear()),
            ("order missing", lambda t: t.market.book[(BID, 500)].pop()),
            ("wrong account", lambda t: t.market.book[(BID, 500)][-1].__setitem__(1, 9)),
            ("remaining > size", lambda t: t.market.book[(BID, 500)][-1].__setitem__(2, 2)),
            ("remaining 0", lambda t: t.market.book[(BID, 500)][-1].__setitem__(2, 0)),
            ("outside not increasing", lambda t: t.market.book[(BID, 500)].reverse()),
            ("position > executed", lambda t: t.market.book[(BID, 500)].insert(1, [10**6, 1, 1])),
            ("wrong price", lambda t: t.market.book.setdefault((BID, 499), []).append(t.market.book[(BID, 500)].pop())),
            ("wrong q", lambda t: t.bank.slots[0].quotes.__setitem__(0, (t.bank.slots[0].quotes[0][0], BID, 1, 500, 1))),
            ("other slot's id", lambda t: t.bank.slots.__setitem__(1, t.bank.slots[0])),
        ):
            t = s.copy()
            mutate(t)
            self.assertFalse(R.valid_book_structure(t), name)


class SectionStructure(unittest.TestCase):
    def sample(self):
        return [Entry(2, 0, 2, MODEL_A[:8], 5, 0, 9, bytes(range(32)), ((10, 1), (11, 2)), ((20, 3), (0, 0))),
                Entry(7, 1, 0, MODEL_A[:8], 0, 0, 1, bytes(32), (), ())]

    def test_round_trip_and_layout(self):
        raw = R.encode_section(self.sample())
        self.assertEqual(len(raw), 2 + (68 + 24) + 68)
        self.assertEqual(R.decode_section(raw, 5), self.sample())
        self.assertEqual(struct.unpack_from("<HHBB", raw, 0), (2, 2, 0, 2))
        self.assertEqual(raw[6:14], MODEL_A[:8])
        self.assertEqual(struct.unpack_from("<QQQ", raw, 14), (5, 0, 9))
        self.assertEqual(raw[38:70], bytes(range(32)))
        self.assertEqual(struct.unpack_from("<HIHIHIHI", raw, 70), (10, 1, 11, 2, 20, 3, 0, 0))
        self.assertEqual(R.decode_section(b"\0\0", 0), [])

    def bad(self, raw, parent=5, rules=R.DEFAULT_RULES):
        with self.assertRaises(NodeInvalid):
            R.decode_section(raw, parent, rules)

    def test_invalidity_rules(self):
        e = self.sample()
        raw = R.encode_section(e)
        self.bad(b"")                                         # no count
        self.bad(b"\0")
        self.bad(raw[:-1])                                    # truncated quotes
        self.bad(raw[:40])                                    # truncated header
        self.bad(raw + b"\0")                                 # trailing bytes
        self.bad(struct.pack("<H", 3) + raw[2:])              # count larger than the entries
        self.bad(struct.pack("<H", 257))                      # more than SLOT_BANK
        self.bad(R.encode_section([e[1], e[0]]))              # descending
        self.bad(R.encode_section([e[0], e[0]]))              # duplicate
        self.bad(R.encode_section([Entry(256)]))              # slot out of range
        self.bad(R.encode_section([Entry(0, 2)]))             # reserved flag bit
        self.bad(R.encode_section([Entry(0, 0x80)]))
        nine = Entry(0, 0, 9, bytes(8), 0, 0, 0, bytes(32), ((1, 1),) * 9, ((1, 1),) * 9)
        self.bad(R.encode_section([nine]))                    # levels over MAX_LEVELS
        self.bad(R.encode_section([Entry(0, input_position=6)]))   # after the parent
        self.bad(R.encode_section([Entry(0, input_time=1)]))       # time without node time
        R.decode_section(R.encode_section([Entry(0, input_time=1)]), 5, Rules(node_time=True))
        self.bad(b"\xff" * (R.SECTION_MAX_BYTES + 1))

    def test_invalid_node_changes_nothing(self):
        s = two_slots()
        before = R.encode_state(s)
        with self.assertRaises(NodeInvalid):
            R.slot_epilogue(s, b"\x01\x00")
        self.assertEqual(R.encode_state(s), before)

    def test_content_outside_guard_is_not_structure(self):
        s = two_slots()
        e = Entry(0, 0, 1, MODEL_A[:8], 0, 0, 0, bytes(32), ((65535, 2**32 - 1),), ((0, 0),))
        R.slot_epilogue(s, R.encode_section([e]))           # accepted, quote omitted
        e = Entry(9, 0, 1, bytes(8), 0, 0, 0, bytes(32), ((500, 1),), ((0, 0),))   # empty slot
        R.slot_epilogue(s, R.encode_section([e]))


class OracleRule(unittest.TestCase):
    def test_import_ends_its_node(self):
        self.assertTrue(R.node_requests_valid([0, 0, R.ORACLE_IMPORT]))
        self.assertTrue(R.node_requests_valid([R.ORACLE_IMPORT]))
        self.assertTrue(R.node_requests_valid([]))
        self.assertFalse(R.node_requests_valid([R.ORACLE_IMPORT, 0]))
        self.assertFalse(R.node_requests_valid([0, R.ORACLE_IMPORT, 0]))
        self.assertTrue(R.node_requests_valid([R.ORACLE_IMPORT, 0], Rules(oracle_import_ends_node=False)))

    def test_execute_node_refuses_import_not_last(self):
        s = two_slots()
        with self.assertRaises(NodeInvalid):
            R.execute_node(s, b"\0\0", [("oracle",), ("trade", R.tx_bytes(R.OP_LIMIT, BID, 400, 1, 5))])
        with self.assertRaises(NotImplementedError):     # value absent: not buildable yet
            R.execute_node(s, b"\0\0", [("oracle",)])

    def test_execute_node_epilogue_then_requests(self):
        s = two_slots()
        s2, res, out = R.execute_node(s, R.encode_section([entry(s, 0, asks=((509, 2),))]),
                                      [("trade", R.tx_bytes(R.OP_LIMIT, BID, 509, 1, 9))])
        self.assertEqual(out[0].fills, 1)                # the node's first request sees the quote
        self.assertEqual(slot_orders(s2), [(ASK, 509, 1)])


class PositionExhaustion(unittest.TestCase):
    def test_positions_stop_below_bit_63(self):
        s = book_state()
        s.market.executed = R.POSITION_LAST - 1
        self.assertIsInstance(limit(s, 1, BID, 300, 1), R.Outcome)
        self.assertEqual(s.market.executed, R.POSITION_LAST)
        self.assertEqual(limit(s, 1, BID, 300, 1), R.POSITION_EXHAUSTED)
        self.assertEqual(R.apply_slot_request(s, 1, R.SLOT_DISABLE, R.body_disable(0, 1)), R.POSITION_EXHAUSTED)


if __name__ == "__main__":
    unittest.main()
