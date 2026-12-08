"""Maker slots driven by agreed node time (tensor/release/docs/oracle.md
section 3) against the existing reference with Rules(node_time=True).

    python3 -B tensor/tests/slots_model/test_node_time.py      (from any directory)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slots_model import reference as R  # noqa: E402
from slots_model.fixtures import MODEL_A, book_state, configure, entry, guard, point, slot_orders, warm  # noqa: E402
from slots_model.reference import BID, Entry, Guard, Rules  # noqa: E402

TIME = Rules(node_time=True)
TIMED = R.FLAG_ENABLED | R.FLAG_TIME_UNIT
T0 = 1_763_400_000_000          # a realistic node time in ms
LAPSE = 1000


def timed_slot(t=T0, lapse=LAPSE, max_age=10**6):
    """Slot 0 owned by account 3, guard in the time unit, its last request at node time t."""
    s = configure(book_state(), 0, 3, guard(flags=TIMED, lapse=lapse, max_age=max_age), t=t, rules=TIME)
    return warm(s, t, TIME)


class LapseInMilliseconds(unittest.TestCase):
    def test_lapse_edge(self):
        s = timed_slot()
        rec, g = s.bank.slots[0], Guard.decode(s.bank.slots[0].guard)
        self.assertEqual(rec.t_owner, T0)
        self.assertTrue(g.time_unit)
        self.assertFalse(R.lapsed(rec, g, s.bank.d, T0 + LAPSE - 1))
        self.assertTrue(R.lapsed(rec, g, s.bank.d, T0 + LAPSE))
        # the same at the placement point
        _, res = point(s, (), T0 + LAPSE - 1, TIME)
        self.assertNotEqual(res.statuses[0], R.LAPSED)
        _, res = point(s, (), T0 + LAPSE, TIME)
        self.assertEqual(res.statuses[0], R.LAPSED)

    def test_decisions_do_not_lapse_a_timed_guard(self):
        s = timed_slot()
        for _ in range(50):                       # many placement points, no time passing
            s, res = point(s, (), T0, TIME)
            self.assertNotEqual(res.statuses[0], R.LAPSED)


class QuietMarket(unittest.TestCase):
    def test_pulled_at_first_node_past_lapse_before_any_request(self):
        s = timed_slot()
        s, res = point(s, [entry(s, 0, bids=((500, 2),), input_time=T0 + 100)], T0 + 100, TIME)
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [(BID, 500, 2)])
        ids = [q[0] for q in s.bank.slots[0].quotes]
        executed = s.market.executed
        for t in (T0 + 300, T0 + 600, T0 + LAPSE - 1):        # quiet nodes: nothing but time
            s, res = point(s, (), t, TIME)
            self.assertEqual(res.statuses[0], R.ACTIVE, t)
            self.assertEqual(slot_orders(s), [(BID, 500, 2)], t)   # still resting
            self.assertEqual(res.changed, [], t)
        self.assertEqual(s.market.executed, executed)
        # The node at T0 + LAPSE carries an owner request: the epilogue runs first and pulls.
        t = T0 + LAPSE
        before = s
        s, res, results = R.execute_node(
            s, R.encode_section([]), [("slot", 3, R.SLOT_ACTIVATE, R.body_activate(0, 10, MODEL_A))], t, TIME)
        self.assertEqual(slot_orders(before), [(BID, 500, 2)])
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assertEqual(len(res.changed), 1)
        slot, _, status, _, cancelled, placed = res.changed[0]
        self.assertEqual((slot, status, cancelled, placed), (0, R.LAPSED, ids, []))
        self.assertEqual(slot_orders(s), [])
        # the request ran after the point, at the node's time (the bank's time_last)
        self.assertEqual(results[0].control, R.CONTROL_OK)
        self.assertEqual(results[0].pulled, [])               # nothing left to pull
        self.assertEqual(s.bank.time_last, t)
        self.assertEqual(s.bank.slots[0].t_owner, t)
        self.assertEqual(results[0].position, executed + 1)   # the point took no position (not format B)

    def test_epilogue_alone_pulls(self):
        s = timed_slot()
        s, _ = point(s, [entry(s, 0, bids=((500, 2),), input_time=T0)], T0, TIME)
        s, res = point(s, (), T0 + LAPSE, TIME)
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assertEqual(slot_orders(s), [])


class MaxAgeInMilliseconds(unittest.TestCase):
    def test_entry_fresh_edge(self):
        g = guard(flags=TIMED, lapse=LAPSE, max_age=100)
        t = T0 + 500
        fresh = lambda input_time: R.entry_fresh(Entry(0, input_time=input_time), g, 0, t)  # noqa: E731
        self.assertTrue(fresh(t - 100))           # exactly max_age old
        self.assertFalse(fresh(t - 101))          # one ms older
        self.assertTrue(fresh(t))
        self.assertFalse(fresh(t + 1))            # after the node's time: stale
        self.assertFalse(R.entry_fresh(Entry(0, input_time=t), g, 0, None))

    def test_max_age_at_the_point(self):
        s = timed_slot(max_age=100)
        t = T0 + 500
        s1, _ = point(s, [entry(s, 0, bids=((500, 1),), input_time=t - 100)], t, TIME)
        self.assertEqual(slot_orders(s1), [(BID, 500, 1)])
        s2, _ = point(s, [entry(s, 0, bids=((500, 1),), input_time=t - 101)], t, TIME)
        self.assertEqual(slot_orders(s2), [])


class BelowParent(unittest.TestCase):
    def test_node_time_below_bank_time_refused(self):
        s, _ = point(book_state(), (), T0, TIME)
        self.assertEqual(s.bank.time_last, T0)
        encoded = R.encode_state(s)
        with self.assertRaisesRegex(R.NodeInvalid, "below the parent"):
            point(s, (), T0 - 1, TIME)
        self.assertEqual(R.encode_state(s), encoded)          # untouched
        s2, _ = point(s, (), T0, TIME)                        # equal is allowed
        self.assertEqual(s2.bank.time_last, T0)


class DecisionUnitUnderNodeTime(unittest.TestCase):
    def test_guard_without_time_unit_counts_decisions(self):
        s = configure(book_state(), 0, 3, guard(lapse=2), t=T0, rules=TIME)
        s = warm(s, T0, TIME)                                  # d = 1, d_owner = 1
        rec, g = s.bank.slots[0], Guard.decode(s.bank.slots[0].guard)
        self.assertFalse(g.time_unit)
        self.assertFalse(R.lapsed(rec, g, s.bank.d, T0 + 10**9))   # time is ignored
        s, res = point(s, [entry(s, 0, bids=((500, 1),))], T0 + 10**9, TIME)   # d = 2
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [(BID, 500, 1)])
        s, res = point(s, (), T0 + 10**9, TIME)                # d = 3: lapsed by count, no time passed
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assertEqual(slot_orders(s), [])

    def test_max_age_without_time_unit_counts_positions(self):
        g = guard(lapse=2, max_age=10)
        self.assertTrue(R.entry_fresh(Entry(0, input_position=90, input_time=0), g, 100, T0 + 10**9))
        self.assertFalse(R.entry_fresh(Entry(0, input_position=89, input_time=0), g, 100, T0))


class RestampAfterIdle(unittest.TestCase):
    """Record section 8 item 1: an idle leader re-stamps its empty stream, and the
    placement point runs again at the new time (node_time_model.Leader)."""

    def test_slot_lapsed_while_idle_is_pulled_before_the_order(self):
        import node_time_model as M
        s = timed_slot()
        s, res = point(s, [entry(s, 0, bids=((500, 2),), input_time=T0 + 100)], T0 + 100, TIME)
        self.assertEqual(slot_orders(s), [(BID, 500, 2)])
        statuses = []
        def run_point(parent, t):
            out, r = point(parent, (), t, TIME)
            statuses.append((t, r.statuses[0]))
            return out
        lead = M.Leader(s, T0 + 100, T0 + 200, point=run_point)    # opened 100 ms after the owner's request
        self.assertEqual(statuses[-1][1], R.ACTIVE)
        for clock in range(T0 + 200, T0 + 10_200, 50):              # 10 s quiet, drive's turns
            lead.step(clock)
        seen = []
        lead.execute(T0 + 10_200, "order", apply=lambda st, ev, t: (seen.append((t, slot_orders(st))), st)[1])
        t_exec, orders_then = seen[0]
        self.assertLess(T0 + 10_200 - t_exec, M.DEFAULT_PARAMS.transit_ms // 2)
        self.assertEqual(statuses[-1][0], lead.t)                   # the point ran at the node's time
        self.assertEqual(statuses[-1][1], R.LAPSED)                  # the owner lapsed while idle
        self.assertEqual(orders_then, [])                            # pulled before the order executes
        # Without the re-stamp the old point (at T0 + 200) leaves the quote resting.
        old = M.Leader(s, T0 + 100, T0 + 200, point=run_point)
        old.events.append("order")
        self.assertEqual(slot_orders(old.state), [(BID, 500, 2)])
        times = [t for t, _ in statuses]
        self.assertTrue(all(b >= a for a, b in zip(times[:-1], times[1:-1])))  # one leader's stamps never decrease


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        sys.exit(1)
    print("PASS")
