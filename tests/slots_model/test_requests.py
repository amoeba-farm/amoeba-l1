"""SLOT_ACTIVATE, SLOT_GUARD, SLOT_DISABLE (spec 2 section 7.1, spec 1 section 8)."""
import unittest

from slots_model import reference as R
from slots_model.fixtures import MODEL_A, MODEL_B, book_state, configure, entry, guard, point, slot_orders, warm
from slots_model.reference import ASK, BID


def quoting():
    s = configure(book_state(), 0, 3)
    s = warm(s)
    s, _ = point(s, [entry(s, 0, bids=((500, 2),), asks=((510, 3),))])
    assert slot_orders(s) == [(BID, 500, 2), (ASK, 510, 3)]
    return s


class Requests(unittest.TestCase):
    def test_each_takes_a_position_and_chains_the_digest(self):
        s = quoting()
        for kind, body in ((R.SLOT_GUARD, R.body_guard(0, 10, guard().encode())),
                           (R.SLOT_ACTIVATE, R.body_activate(0, 11, MODEL_A)),
                           (R.SLOT_DISABLE, R.body_disable(0, 12)),
                           (R.SLOT_DISABLE, R.body_disable(0, 12))):       # stale: still a position
            p, d = s.market.executed, s.market.digest
            r = R.apply_slot_request(s, 3, kind, body)
            self.assertEqual(r.position, p + 1)
            self.assertNotEqual(s.market.digest, d)

    def test_seq_strictly_increasing_shared_across_kinds(self):
        s = quoting()
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(0, 2)).control, R.SLOT_STALE)
        self.assertEqual(slot_orders(s), [(BID, 500, 2), (ASK, 510, 3)])     # stale changes nothing
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(0, 3)).control, R.CONTROL_OK)
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_GUARD,
                                              R.body_guard(0, 3, guard().encode())).control, R.SLOT_STALE)

    def test_not_owner_and_unknown_slot(self):
        s = quoting()
        r = R.apply_slot_request(s, 4, R.SLOT_DISABLE, R.body_disable(0, 99))
        self.assertEqual(r.control, R.SLOT_NOT_OWNER)
        self.assertEqual(slot_orders(s), [(BID, 500, 2), (ASK, 510, 3)])
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(5, 99)).control,
                         R.SLOT_NOT_OWNER)                                   # unassigned slot
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(256, 99)).control,
                         R.SLOT_UNKNOWN)
        self.assertEqual(s.bank.slots[0].seq, 2)

    def test_malformed_takes_no_position(self):
        s = quoting()
        before = R.encode_state(s)
        bodies = [
            (R.SLOT_DISABLE, R.body_disable(0, 9)[:63]),
            (R.SLOT_DISABLE, R.body_disable(0, 9) + b"\0"),
            (R.SLOT_DISABLE, R.body_disable(0, 9)[:2] + b"\1" + R.body_disable(0, 9)[3:]),
            (R.SLOT_DISABLE, R.body_disable(0, 9)[:4] + b"\1" + R.body_disable(0, 9)[5:]),
            (R.SLOT_DISABLE, R.body_disable(0, 9)[:63] + b"\1"),
            (R.SLOT_GUARD, R.body_guard(0, 9, guard().encode())[:48] + b"\1" + bytes(15)),
            (R.SLOT_ACTIVATE, R.body_activate(0, 9, MODEL_A)[:48] + b"\2" + bytes(15)),
            (R.SLOT_ACTIVATE, R.body_activate(0, 9, MODEL_A)[:63] + b"\1"),
            (R.SLOT_ACTIVATE, R.body_activate(0, 9, bytes(32))),
            (3, R.body_disable(0, 9)),
        ]
        for kind, body in bodies:
            self.assertEqual(R.apply_slot_request(s, 3, kind, body), R.MALFORMED)
        self.assertEqual(R.encode_state(s), before)

    def test_disable_pulls_at_once(self):
        s = quoting()
        r = R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(0, 9))
        self.assertEqual((r.control, r.lots, len(r.pulled)), (R.CONTROL_OK, 5, 2))
        self.assertEqual(slot_orders(s), [])
        self.assertEqual(s.bank.slots[0].status, R.DISABLED)
        self.assertFalse(R.Guard.decode(s.bank.slots[0].guard).enabled)
        self.assertTrue(R.valid_book_structure(s))
        # an outside order sequenced right after sees no slot quote
        o = R.apply_trade(s, R.tx_bytes(R.OP_LIMIT, ASK, 500, 7, 9))
        self.assertEqual(o.filled, 5)   # only the outside bid of 5 at 500
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.DISABLED)
        # enabling SLOT_GUARD brings it back
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 10, guard().encode()))
        s, res = point(s, [entry(s, 0, asks=((520, 2),))])
        self.assertEqual(res.statuses[0], R.WAITING)  # no outside bid left: mid absent

    def test_valid_guard_does_not_pull(self):
        s = quoting()
        r = R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 9, guard(band=1).encode()))
        self.assertEqual((r.control, r.pulled), (R.CONTROL_OK, []))
        self.assertEqual(len(slot_orders(s)), 2)
        s, _ = point(s)                     # the new band (1 from 505) withdraws both at the point
        self.assertEqual(slot_orders(s), [])

    def test_activate_pull_flag(self):
        s = quoting()
        r = R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, 9, MODEL_B, pull=False))
        self.assertEqual(r.pulled, [])
        self.assertEqual(len(slot_orders(s)), 2)
        r = R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, 10, MODEL_B, pull=True))
        self.assertEqual(len(r.pulled), 2)
        self.assertEqual(slot_orders(s), [])

    def test_activation_switches_model_for_entries(self):
        s = quoting()
        R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, 9, MODEL_B))
        s, _ = point(s, [entry(s, 0, bids=((499, 1),), model=MODEL_A)])     # old model: ignored
        self.assertEqual(slot_orders(s), [(BID, 500, 2), (ASK, 510, 3)])
        s, _ = point(s, [entry(s, 0, bids=((499, 1),), model=MODEL_B)])
        self.assertEqual(slot_orders(s), [(BID, 499, 1)])

    def test_activation_racing_a_placement_point(self):
        """One outcome only: a request and a point never share a position. An
        activation inside node N is read by the point at N's end; the point at N's
        start (before it) applied the section under the old model."""
        s = quoting()
        section = R.encode_section([entry(s, 0, bids=((499, 1),), model=MODEL_B)])
        act = ("slot", 3, R.SLOT_ACTIVATE, R.body_activate(0, 9, MODEL_B))
        n1, res, _ = R.execute_node(s, section, [act])
        self.assertEqual(slot_orders(n1), [(BID, 500, 2), (ASK, 510, 3)])   # B's entry ignored at N's start
        n2, _ = point(n1, [entry(n1, 0, bids=((499, 1),), model=MODEL_B)])
        self.assertEqual(slot_orders(n2), [(BID, 499, 1)])
        again, _, _ = R.execute_node(s, section, [act])
        self.assertEqual(R.encode_state(again), R.encode_state(n1))

    def test_activation_bound(self):
        s = quoting()
        seq = 10
        window = (s.bank.d + 1) // R.ACTIVATION_WINDOW
        used = s.bank.slots[0].act_count if s.bank.slots[0].act_window == window else 0
        for _ in range(R.ACTIVATIONS_MAX - used):
            seq += 1
            self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, seq, MODEL_B)).control,
                             R.CONTROL_OK)
        seq += 1
        r = R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, seq, MODEL_A))
        self.assertEqual(r.control, R.SLOT_ACTIVATION_BOUND)
        self.assertEqual(s.bank.slots[0].model, MODEL_B)
        self.assertEqual(s.bank.slots[0].seq, seq - 1)     # rejected: seq not consumed
        # guards and disables are not bounded
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, seq, guard().encode())).control,
                         R.CONTROL_OK)
        # the next window allows activations again
        while (s.bank.d + 1) // R.ACTIVATION_WINDOW == window:
            s, _ = point(s)
        seq += 1
        self.assertEqual(R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, seq, MODEL_A)).control,
                         R.CONTROL_OK)

    def test_request_refreshes_lapse_only_when_accepted(self):
        s = quoting()
        d_owner = s.bank.slots[0].d_owner
        R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(0, 1))           # stale
        self.assertEqual(s.bank.slots[0].d_owner, d_owner)
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 9, guard().encode()))
        self.assertEqual(s.bank.slots[0].d_owner, s.bank.d + 1)


if __name__ == "__main__":
    unittest.main()
