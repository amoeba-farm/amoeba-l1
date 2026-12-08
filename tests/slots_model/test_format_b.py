"""Commitment format B (Rules(fmt_b=True), the device's -DTC_FORMAT_B=1): no market
digest, a placement point takes a stream position with a b1 record and leaf."""
import struct
import unittest
from dataclasses import replace

import format_b_model as fb
from slots_model import reference as R
from slots_model.fixtures import book_state, configure, entry, guard, limit, point, warm
from slots_model.reference import ASK, BID, Rules

B = Rules(fmt_b=True)
ZERO = bytes(32)


def b_state(s):
    """A fixture state as format B holds it: the digest is 32 zero bytes."""
    s = s.copy()
    s.market.digest = ZERO
    return s


def two_slots():
    s = book_state()
    configure(s, 0, 3)
    configure(s, 1, 4, guard(levels_max=2))
    return b_state(warm(s))


class FormatB(unittest.TestCase):
    def test_trivial_point(self):
        s, res = point(R.State(), (), rules=B)
        self.assertEqual(s.market.executed, 1)
        self.assertEqual(res.position, 1)
        shash = R.section_hash(b"\0\0")
        record = struct.pack("<Q", 1) + shash + bytes(R.SLOT_BANK) + struct.pack("<H", 0)
        self.assertEqual(res.record, record)
        self.assertEqual(res.record_hash, R.sha(R.domain("amoeba/tensor/slot-placement/b1") + record))
        self.assertEqual(res.leaf, fb.placement_leaf(res.record_hash, fb.outcome_head(1, 3, 0, 0, 0, 0, 1)))
        self.assertEqual(R.encode_state(s, fmt_b=True)[12:44], ZERO)

    def test_point_matches_v1_but_for_position_and_digest(self):
        s = two_slots()
        es = [entry(s, 0, bids=((503, 1),), asks=((507, 1),)), entry(s, 1, bids=((502, 2), (501, 1)))]
        s1, v1 = point(s, es)
        sb, b = point(s, es, rules=B)
        self.assertEqual((v1.statuses, v1.changed, v1.section_hash), (b.statuses, b.changed, b.section_hash))
        self.assertEqual(b.record, v1.record[:40] + bytes(b.statuses) + v1.record[40:])
        self.assertEqual(sb.market.executed, s.market.executed + 1)
        self.assertEqual(sb.market.digest, ZERO)
        self.assertNotEqual(s1.market.digest, s.market.digest)
        self.assertEqual(sb.market.book, s1.market.book)
        self.assertEqual(sb.bank.slots, s1.bank.slots)
        self.assertEqual(b.leaf, fb.placement_point_leaf(b.position, b.record_hash, len(b.changed), sb.bank.d))
        self.assertTrue(R.valid_book_structure(sb))

    def test_status_change_changes_the_leaf(self):
        s = two_slots()
        _, a = point(s, (), rules=B)
        t = s.copy()
        t.bank.slots[1].guard = replace(guard(), flags=0).encode()   # slot 1 now DISABLED
        _, b = point(t, (), rules=B)
        self.assertEqual((a.position, len(a.changed)), (b.position, len(b.changed)))
        self.assertNotEqual(a.statuses, b.statuses)
        self.assertNotEqual(a.leaf, b.leaf)

    def test_nodes_take_positions_and_keep_the_digest_zero(self):
        s = two_slots()
        start = s.market.executed
        nodes = [
            ([entry(s, 0, bids=((503, 1),), asks=((507, 2),))], [("trade", R.tx_bytes(R.OP_LIMIT, BID, 507, 1, 5))]),
            ([], [("slot", 3, R.SLOT_GUARD, R.body_guard(0, 10, guard(band=40).encode())),
                  ("trade", R.tx_bytes(R.OP_LIMIT, ASK, 520, 3, 6))]),
            ([], []),
        ]
        positions = []
        for section_entries, requests in nodes:
            before = s.market.executed
            s, res, out = R.execute_node(s, R.encode_section(section_entries), requests, rules=B)
            self.assertEqual(res.position, before + 1)
            self.assertEqual(s.market.executed, before + 1 + len(requests))
            self.assertEqual([o.position for o in out], list(range(before + 2, before + 2 + len(requests))))
            self.assertEqual(s.market.digest, ZERO)
            self.assertEqual(R.encode_state(s, fmt_b=True)[12:44], ZERO)
            self.assertTrue(R.valid_book_structure(s))
            positions.append(res.position)
        self.assertEqual(s.market.executed, start + 3 + 3)
        self.assertEqual(s.bank.d, 4)
        self.assertEqual(len(set(positions)), 3)

    def test_trades_and_requests_do_not_chain(self):
        s = b_state(book_state())
        R.apply_trade(s, R.tx_bytes(R.OP_LIMIT, BID, 505, 1, 7), fmt_b=True)
        R.assign_slot(s, 2, 9)
        R.apply_slot_request(s, 9, R.SLOT_ACTIVATE, R.body_activate(2, 1, bytes([5]) * 32), rules=B)
        self.assertEqual(s.market.digest, ZERO)
        limit(s, 7, ASK, 530, 1)                  # format 2 still chains
        self.assertNotEqual(s.market.digest, ZERO)

    def test_roots(self):
        s, _ = point(R.State(), (), rules=B)
        m = R.market_root_b(s.market)
        t = s.copy()
        t.market.digest = bytes([1]) * 32
        self.assertEqual(R.market_root_b(t.market), m)
        root = fb.state_root_b1s(fb.GENESIS, m, ZERO, R.bank_root(s.bank))
        self.assertNotEqual(root, fb.state_root_b1s(fb.GENESIS, m, ZERO, R.bank_root(R.Bank())))


if __name__ == "__main__":
    unittest.main()
