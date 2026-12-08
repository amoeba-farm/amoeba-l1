"""Property tests: random states and sections against invariants checked here
independently of the epilogue's own code path. SLOTS_PROPERTY_CASES sets the count."""
import os
import random
import unittest

from slots_model import reference as R
from slots_model.randomized import churn, random_entry, random_section, random_state
from slots_model.reference import ASK, BID, Entry, Guard

CASES = int(os.environ.get("SLOTS_PROPERTY_CASES", "300"))


def outside_orders(m):
    return sorted((side, price, tuple(o)) for (side, price), lv in m.book.items() for o in lv if not o[0] & R.SLOT_BIT)


def check_guard_holds(test, before, after, res):
    """Every slot quote resting after a point satisfies its slot's guard against the
    reference of the snapshot; slots not ACTIVE rest nothing."""
    refs = R.references(before)
    for slot, rec in enumerate(after.bank.slots):
        if rec.status != R.ACTIVE:
            test.assertEqual(rec.quotes, [], (slot, rec.status))
            continue
        g = Guard.decode(rec.guard)
        test.assertTrue(R.guard_valid(rec.guard) and g.enabled and rec.model != R.NO_MODEL)
        r = refs[g.ref]
        test.assertIsNotNone(r)
        net = before.market.balances.get(rec.owner, [0, 0])[0]
        total = {BID: 0, ASK: 0}
        for side, level, price, remaining in R.resting_quotes(after.market, rec):
            test.assertLess(level, g.levels_max)
            test.assertTrue(0 <= price < R.TICKS and 1 <= remaining <= g.max_size)
            test.assertLessEqual(abs(price - r), g.band)
            total[side] += remaining
        if total[BID]:
            test.assertLessEqual(net + total[BID], g.position_limit)
        if total[ASK]:
            test.assertGreaterEqual(net - total[ASK], -g.position_limit)


class Properties(unittest.TestCase):
    def test_random_points(self):
        rng = random.Random(20261116)
        for case in range(CASES):
            s = random_state(rng, slots=rng.randint(1, 10), capacity=rng.choice([None, None, 20, 12]))
            sec = random_section(rng, s)
            s1, res1 = R.slot_epilogue(s, sec)
            s2, res2 = R.slot_epilogue(s, sec)
            # determinism: same bytes, same record
            self.assertEqual(R.encode_state(s1), R.encode_state(s2), case)
            self.assertEqual(res1.record, res2.record)
            # guard holds; book valid and never crossed; outside orders and balances untouched
            check_guard_holds(self, s, s1, res1)
            self.assertTrue(R.valid_book_structure(s1), case)
            self.assertEqual(outside_orders(s.market), outside_orders(s1.market))
            self.assertEqual(s.market.balances, s1.market.balances)
            self.assertEqual(s.market.executed, s1.market.executed)
            # no placed quote crosses the outside book
            xb, xa = s.market.best(BID, True), s.market.best(ASK, True)
            for c in res1.changed:
                for _, side, _, price, _ in c[5]:
                    if side == BID and xa is not None:
                        self.assertLess(price, xa)
                    if side == ASK and xb is not None:
                        self.assertGreater(price, xb)

    def test_failing_only_sections_leave_book_unchanged(self):
        rng = random.Random(7)
        for case in range(CASES // 2):
            s = random_state(rng, slots=rng.randint(1, 8))
            # start from no resting slot quotes
            for slot, rec in enumerate(s.bank.slots):
                if rec.quotes:
                    R.pull(s, slot)
            entries = []
            for slot, rec in enumerate(s.bank.slots):
                if rec.owner == R.NO_OWNER:
                    continue
                g = Guard.decode(rec.guard)
                bad = rng.choice(["band", "size", "grid", "level"])
                r = R.references(s).get(g.ref)   # the slot's own reference kind
                r = 500 if r is None else r
                if bad == "band":
                    q = (min(1023, r + g.band + 1) if r + g.band + 1 <= 1023 else 1023, 1)
                    q = q if abs(q[0] - r) > g.band else (1024, 1)
                elif bad == "size":
                    q = (r, 0 if g.max_size == 2**32 - 1 else g.max_size + 1)
                elif bad == "grid":
                    q = (1024 + rng.randint(0, 60000), 1)
                else:
                    q = None
                if q is None:
                    levels = g.levels_max + 1 if g.levels_max < 8 else 0
                    bids = tuple(((0, 0) if k < levels - 1 else (r, 1)) for k in range(levels))
                    entries.append(Entry(slot, 0, levels, rec.model[:8], s.market.executed, 0, 1, bytes(32),
                                         bids, ((0, 0),) * levels))
                else:
                    entries.append(Entry(slot, 0, 1, rec.model[:8], s.market.executed, 0, 1, bytes(32), (q,), (q,)))
            s1, res = R.slot_epilogue(s, R.encode_section(entries))
            self.assertEqual(s1.market.book, s.market.book, case)

    def test_random_streams_keep_structure(self):
        """Points, outside trades and slot requests interleaved: the book structure check
        holds after every step and no slot quote outlives its guard at a point."""
        rng = random.Random(99)
        for case in range(max(1, CASES // 10)):
            s = random_state(rng, slots=rng.randint(1, 6))
            for step in range(20):
                before = s
                s, res = R.slot_epilogue(s, random_section(rng, s))
                check_guard_holds(self, before, s, res)
                self.assertTrue(R.valid_book_structure(s), (case, step))
                churn(rng, s)
                self.assertTrue(R.valid_book_structure(s), (case, step))

    def test_random_malformed_sections_refused_or_parsed_exactly(self):
        rng = random.Random(5)
        for case in range(CASES):
            s = random_state(rng, slots=3)
            raw = bytearray(random_section(rng, s))
            for _ in range(rng.randint(1, 3)):
                op = rng.random()
                if op < 0.4 and raw:
                    raw[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
                elif op < 0.7 and raw:
                    del raw[rng.randrange(len(raw)):]
                else:
                    raw += bytes([rng.getrandbits(8)])
            before = R.encode_state(s)
            try:
                entries = R.decode_section(bytes(raw), s.market.executed)
            except R.NodeInvalid:
                with self.assertRaises(R.NodeInvalid):
                    R.slot_epilogue(s, bytes(raw))
                self.assertEqual(R.encode_state(s), before)
                continue
            self.assertEqual(R.encode_section(entries), bytes(raw))   # one encoding a parse
            s1, res = R.slot_epilogue(s, bytes(raw))
            check_guard_holds(self, s, s1, res)


if __name__ == "__main__":
    unittest.main()
