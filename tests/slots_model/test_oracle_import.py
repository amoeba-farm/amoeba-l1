"""The oracle import of the oracle integration (tensor/release/docs/oracle.md):
the bank's oracle tick, its encoding, the re-guard at the next placement point, and
the node rule. Off (the default bank, Rules()), nothing changes."""
import struct
import unittest

from slots_model import reference as R
from slots_model.fixtures import book_state, configure, entry, guard, point, slot_orders, tx_bytes
from slots_model.reference import ASK, BID, NodeInvalid, Rules

ON = Rules(oracle_available=True)


def oracle_row(market, n, value):
    # TxVector: version, op 5, side, flags, market, account, price, qty, pad, nonce, target n, reserved[0] value
    return struct.pack("<BBBBIIIIIQQQQQ", 0, 5, 0, 0, market, 0, 0, 0, 0, 0, n, value, 0, 0)


def oracle_slot(band=10):
    s = book_state()
    s.bank.oracle_on = True
    configure(s, 0, 3, guard(ref=R.REF_ORACLE, band=band), rules=ON)
    return s


class OracleImport(unittest.TestCase):
    def test_off_is_unchanged(self):
        s = book_state()
        self.assertEqual(len(s.bank.fields()), 8 + 3 + 9 + 8)
        self.assertIsNone(R.oracle_reference(s))
        with self.assertRaises(NotImplementedError):
            R.execute_node(s, R.encode_section([]), [("oracle", oracle_row(0, 1, 1), 1)])

    def test_bank_field_and_round_trip(self):
        s = oracle_slot()
        self.assertEqual(s.bank.fields()[-3:], b"\0\0\0")
        s2, _, results = R.execute_node(s, R.encode_section([]), [("oracle", oracle_row(0, 7, 1), 505)], rules=ON)
        self.assertEqual(results[0].status, R.STATUS_ACCEPTED)
        self.assertEqual(s2.bank.fields()[-3:], struct.pack("<HB", 505, 1))
        self.assertEqual(R.oracle_reference(s2, ON), 505)
        raw = R.encode_state(s2)
        self.assertEqual(R.encode_state(R.decode_state(raw, oracle_on=True)), raw)
        # the import is a stream row: one position, the digest moves
        self.assertEqual(s2.market.executed, s.market.executed + 1)
        self.assertNotEqual(s2.market.digest, s.market.digest)

    def test_import_ends_its_node(self):
        s = oracle_slot()
        row = ("oracle", oracle_row(0, 7, 1), 505)
        with self.assertRaises(NodeInvalid):
            R.execute_node(s, R.encode_section([]), [row, ("trade", tx_bytes(R.OP_LIMIT, BID, 499, 1, 1))], rules=ON)
        R.execute_node(s, R.encode_section([]), [("trade", tx_bytes(R.OP_LIMIT, BID, 499, 1, 1)), row], rules=ON)

    def test_next_point_reguards_resting_quotes(self):
        s = oracle_slot(band=10)
        s, _, _ = R.execute_node(s, R.encode_section([]), [("oracle", oracle_row(0, 1, 1), 505)], rules=ON)
        s, _ = point(s, [], rules=ON)  # R_last for the oracle exists from here (F6)
        s, _ = point(s, [entry(s, 0, bids=((503, 3),), asks=((509, 5),))], rules=ON)
        self.assertEqual(slot_orders(s, 0), [(BID, 503, 3), (ASK, 509, 5)])
        # the oracle moves 505 -> 515 (jump 10 <= 20): 503 is 12 from it (> band 10), 509 is 6
        s, _, _ = R.execute_node(s, R.encode_section([]), [("oracle", oracle_row(0, 2, 1), 515)], rules=ON)
        self.assertEqual(slot_orders(s, 0), [(BID, 503, 3), (ASK, 509, 5)], "nothing moves inside the node")
        s, _ = point(s, [], rules=ON)  # no new output: the resting quotes are re-guarded
        self.assertEqual(slot_orders(s, 0), [(ASK, 509, 5)])
        self.assertTrue(R.valid_book_structure(s))


if __name__ == "__main__":
    unittest.main()
