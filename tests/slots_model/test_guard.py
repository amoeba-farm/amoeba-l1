"""Guard parameters, reference prices, per-quote tests and fail-safes (spec 2 section 3)."""
import struct
import unittest
from dataclasses import replace

from slots_model import reference as R
from slots_model.fixtures import (MODEL_A, MODEL_B, book_state, configure, entry, guard, limit, point,
                                  slot_orders, warm)
from slots_model.reference import ASK, BID, Guard, Rules

TIME = Rules(node_time=True)


class GuardVector(unittest.TestCase):
    def valid(self, rules=R.DEFAULT_RULES, **kw):
        return R.guard_valid(guard(**kw).encode(), rules)

    def test_layout_offsets(self):
        g = Guard(3, 0x03, 2, 4, 0x0102, 0x0304, 0x05060708, 0x090A0B0C, 0x0D0E0F10, 0x11121314, 0)
        raw = g.encode()
        self.assertEqual(len(raw), 32)
        self.assertEqual(raw[0], 3)
        self.assertEqual(raw[1], 3)
        self.assertEqual(raw[2], 2)
        self.assertEqual(raw[3], 4)
        self.assertEqual(struct.unpack_from("<H", raw, 4)[0], 0x0102)
        self.assertEqual(struct.unpack_from("<H", raw, 6)[0], 0x0304)
        self.assertEqual(struct.unpack_from("<I", raw, 8)[0], 0x05060708)
        self.assertEqual(struct.unpack_from("<I", raw, 12)[0], 0x090A0B0C)
        self.assertEqual(struct.unpack_from("<I", raw, 16)[0], 0x0D0E0F10)
        self.assertEqual(struct.unpack_from("<I", raw, 20)[0], 0x11121314)
        self.assertEqual(raw[24:], bytes(8))
        self.assertEqual(Guard.decode(raw), g)

    def test_version(self):
        self.assertTrue(self.valid(version=3))
        for v in (0, 1, 2, 4, 255):
            self.assertFalse(self.valid(version=v), v)

    def test_flags(self):
        self.assertTrue(self.valid(flags=0))      # disabled but valid
        self.assertTrue(self.valid(flags=1))
        self.assertFalse(self.valid(flags=2))     # time unit without node time
        self.assertFalse(self.valid(flags=3))
        self.assertTrue(self.valid(TIME, flags=3))
        self.assertTrue(self.valid(TIME, flags=2))
        for bit in range(2, 8):
            self.assertFalse(self.valid(TIME, flags=1 | 1 << bit), bit)

    def test_ref(self):
        for ref in (1, 2, 3):
            self.assertTrue(self.valid(ref=ref))
        for ref in (0, 4, 255):
            self.assertFalse(self.valid(ref=ref))

    def test_levels_max(self):
        for v in (1, 8):
            self.assertTrue(self.valid(levels_max=v))
        for v in (0, 9, 255):
            self.assertFalse(self.valid(levels_max=v))

    def test_band(self):
        for v in (1, 1023):
            self.assertTrue(self.valid(band=v))
        for v in (0, 1024, 65535):
            self.assertFalse(self.valid(band=v))

    def test_jump_bound(self):
        for v in (0, 1023):
            self.assertTrue(self.valid(jump_bound=v))
        for v in (1024, 65535):
            self.assertFalse(self.valid(jump_bound=v))

    def test_max_size(self):
        for v in (1, 2**32 - 1):
            self.assertTrue(self.valid(max_size=v))
        self.assertFalse(self.valid(max_size=0))

    def test_position_limit_and_max_age_any_u32(self):
        for v in (0, 1, 2**32 - 1):
            self.assertTrue(self.valid(position_limit=v))
            self.assertTrue(self.valid(max_age=v))

    def test_lapse(self):
        for v in (1, 2**32 - 1):
            self.assertTrue(self.valid(lapse=v))
        self.assertFalse(self.valid(lapse=0))

    def test_reserved(self):
        for v in (1, 1 << 63, 2**64 - 1):
            self.assertFalse(self.valid(reserved=v))
        raw = bytearray(guard().encode())
        for i in range(24, 32):
            bad = bytearray(raw)
            bad[i] = 1
            self.assertFalse(R.guard_valid(bytes(bad)), i)


class References(unittest.TestCase):
    def test_outside_mid_floor(self):
        self.assertEqual(R.outside_mid(book_state().market), 505)
        self.assertEqual(R.outside_mid(book_state(asks=((2, 511, 1),)).market), 505)  # floor

    def test_mid_absent_empty_or_one_sided(self):
        self.assertIsNone(R.outside_mid(book_state(bids=(), asks=()).market))
        self.assertIsNone(R.outside_mid(book_state(bids=()).market))
        self.assertIsNone(R.outside_mid(book_state(asks=()).market))

    def test_mid_excludes_slot_quotes(self):
        s = configure(book_state(), 0, 3)
        s = warm(s)
        s, _ = point(s, [entry(s, 0, bids=((508, 1),), asks=((509, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 508, 1), (ASK, 509, 1)])
        self.assertEqual(s.market.best(BID), 508)
        self.assertEqual(R.outside_mid(s.market), 505)

    def test_mid_skips_level_of_only_slot_quotes_but_counts_mixed_level(self):
        s = configure(book_state(), 0, 3)
        s = warm(s)
        s, _ = point(s, [entry(s, 0, bids=((506, 1),))])
        limit(s, 4, BID, 506, 1)          # an outside order joins the slot's level
        self.assertEqual(R.outside_mid(s.market), (506 + 510) // 2)

    def test_oracle_absent(self):
        self.assertIsNone(R.oracle_reference(book_state()))
        # With the oracle integration's import (test_oracle_import.py): still absent
        # until the market's first oracle import; nothing stands in for it.
        self.assertIsNone(R.oracle_reference(book_state(), Rules(oracle_available=True)))

    def test_last_fill(self):
        s = book_state()
        self.assertIsNone(s.bank.last_fill)
        limit(s, 4, BID, 512, 2)
        self.assertEqual(s.bank.last_fill, 510)
        limit(s, 5, ASK, 0, 6)  # takes 3 at 510 then 5 at 500 (last fill 500)
        self.assertEqual(s.bank.last_fill, 500)


class QuoteTests(unittest.TestCase):
    G = guard(levels_max=2, band=10, max_size=50, position_limit=100)

    def run_guard(self, candidate, r=500, net=0, g=None):
        return R.guard_quotes(candidate, g or self.G, r, net)

    def test_level_limit(self):
        self.assertEqual(len(self.run_guard([(BID, 0, 495, 1), (BID, 1, 494, 1), (BID, 2, 493, 1)])), 2)

    def test_price_grid(self):
        g = guard(band=1023, levels_max=1)
        self.assertEqual(self.run_guard([(BID, 0, 1023, 1)], r=1000, g=g), [(BID, 0, 1023, 1)])
        self.assertEqual(self.run_guard([(BID, 0, 1024, 1)], r=1000, g=g), [])
        self.assertEqual(self.run_guard([(BID, 0, 0, 1)], r=0, g=g), [(BID, 0, 0, 1)])
        self.assertEqual(self.run_guard([(BID, 0, 65535, 1)], r=1000, g=g), [])

    def test_size_range(self):
        self.assertEqual(self.run_guard([(BID, 0, 500, 0)]), [])
        self.assertEqual(self.run_guard([(BID, 0, 500, 50)]), [(BID, 0, 500, 50)])
        self.assertEqual(self.run_guard([(BID, 0, 500, 51)]), [])

    def test_band_edges(self):
        self.assertEqual(len(self.run_guard([(BID, 0, 490, 1), (ASK, 0, 510, 1)])), 2)
        self.assertEqual(self.run_guard([(BID, 0, 489, 1), (ASK, 0, 511, 1)]), [])

    def test_reference_absent_keeps_nothing(self):
        self.assertEqual(self.run_guard([(BID, 0, 500, 1)], r=None), [])

    def test_position_limit_accumulates_across_levels(self):
        kept = self.run_guard([(BID, 0, 499, 40), (BID, 1, 498, 40)], net=20)
        self.assertEqual(kept, [(BID, 0, 499, 40), (BID, 1, 498, 40)])           # 20+80 = 100
        kept = self.run_guard([(BID, 0, 499, 40), (BID, 1, 498, 41)], net=20)
        self.assertEqual(kept, [(BID, 0, 499, 40)])                              # 101 > 100
        kept = self.run_guard([(ASK, 0, 501, 50), (ASK, 1, 502, 50)], net=-1)
        self.assertEqual(kept, [(ASK, 0, 501, 50)])                              # -101 < -100
        # sides accumulate separately
        kept = self.run_guard([(BID, 0, 499, 50), (ASK, 0, 501, 50)], net=50)
        self.assertEqual(kept, [(BID, 0, 499, 50), (ASK, 0, 501, 50)])

    def test_omitted_quote_does_not_count(self):
        kept = self.run_guard([(BID, 0, 499, 50), (BID, 1, 498, 30)], net=60)
        self.assertEqual(kept, [(BID, 1, 498, 30)])

    def test_position_limit_zero_and_beyond(self):
        g = guard(position_limit=0, levels_max=1)
        self.assertEqual(R.guard_quotes([(BID, 0, 500, 1), (ASK, 0, 501, 1)], g, 500, 0), [])
        g = guard(position_limit=10, levels_max=1)
        self.assertEqual(R.guard_quotes([(BID, 0, 500, 1), (ASK, 0, 501, 1)], g, 500, 11), [(ASK, 0, 501, 1)])

    def test_i64_overflow_checked(self):
        g = guard(position_limit=2**32 - 1, max_size=2**32 - 1)
        self.assertEqual(R.guard_quotes([(BID, 0, 500, 5)], g, 500, R.I64_MAX - 2), [])
        self.assertEqual(R.guard_quotes([(ASK, 0, 500, 5)], g, 500, R.I64_MIN + 2), [])


class FailSafes(unittest.TestCase):
    """F1-F9 at a placement point (F10 is a consensus failure, outside the reference)."""

    def ready(self, g=None, rules=None, t=None):
        s = configure(book_state(), 0, 3, g, t=t, rules=rules)
        s = warm(s, t, rules)
        s, _ = point(s, [entry(s, 0, bids=((500, 2),), asks=((510, 2),))], t, rules)
        self.assertEqual(slot_orders(s), [(BID, 500, 2), (ASK, 510, 2)])
        self.assertEqual(s.bank.slots[0].status, R.ACTIVE)
        return s

    def assert_withdrawn(self, s, status):
        self.assertEqual(slot_orders(s), [])
        self.assertEqual(s.bank.slots[0].status, status)
        self.assertTrue(R.valid_book_structure(s))

    def test_f1_no_owner(self):
        s = book_state()
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.EMPTY)
        self.assertEqual(slot_orders(s), [])

    def test_f2_invalid_guard(self):
        s = self.ready()
        bad = guard(band=0).encode()
        r = R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 10, bad))
        self.assertEqual(r.control, R.SLOT_INVALID_PARAMS)
        self.assert_withdrawn(s, R.INVALID)              # pulled at its own position
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assert_withdrawn(s, R.INVALID)
        r = R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 11, guard().encode()))
        self.assertEqual(r.control, R.CONTROL_OK)
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(slot_orders(s), [(BID, 500, 2)])

    def test_f3_disabled_by_guard(self):
        s = self.ready()
        r = R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 10, guard(flags=0).encode()))
        self.assertEqual((r.control, r.lots), (R.CONTROL_OK, 4))
        self.assert_withdrawn(s, R.DISABLED)
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assert_withdrawn(s, R.DISABLED)

    def test_f4_no_model(self):
        s = book_state()
        R.assign_slot(s, 0, 3)
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 1, guard().encode()))
        s = warm(s)
        s, res = point(s, [entry(s, 0, bids=((500, 2),), model=bytes(32))])
        self.assertEqual(res.statuses[0], R.NO_MODEL_STATUS)
        self.assertEqual(slot_orders(s), [])

    def test_f5_lapse_in_decisions(self):
        s = configure(book_state(), 0, 3, guard(lapse=3))
        # d_owner = 1: points 1, 2, 3 quote (d - d_owner = 0, 1, 2), point 4 lapses
        s = warm(s)
        for _ in range(2):
            s, res = point(s, [entry(s, 0, bids=((500, 2),))])
            self.assertEqual(res.statuses[0], R.ACTIVE)
            self.assertEqual(slot_orders(s), [(BID, 500, 2)])
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assert_withdrawn(s, R.LAPSED)
        # any accepted owner slot request clears it
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 9, guard(lapse=3).encode()))
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.ACTIVE)

    def test_f5_lapse_quiet_market_counts_points_not_requests(self):
        """A lapsed owner in a quiet market: with no requests at all, lapse still
        trips at the placement points (empty nodes); with no points it cannot."""
        s = configure(book_state(), 0, 3, guard(lapse=2))
        s = warm(s)
        s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
        executed = s.market.executed
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assertEqual(s.market.executed, executed)   # no request ran

    def test_f5_lapse_in_time(self):
        g = guard(flags=R.FLAG_ENABLED | R.FLAG_TIME_UNIT, lapse=1000, max_age=10**6)
        s = configure(book_state(), 0, 3, g, t=5000, rules=TIME)
        s = warm(s, 5000, TIME)
        s, res = point(s, [entry(s, 0, bids=((500, 2),), input_time=5000)], 5999, TIME)
        self.assertEqual(res.statuses[0], R.ACTIVE)
        # a quiet second: the first node after the silence pulls before any request
        s, res = point(s, (), 6000, TIME)
        self.assertEqual(res.statuses[0], R.LAPSED)
        self.assertEqual(slot_orders(s), [])
        R.apply_slot_request(s, 3, R.SLOT_DISABLE, R.body_disable(0, 9), 6000, TIME)
        self.assertEqual(s.bank.slots[0].t_owner, 6000)

    def test_time_rules(self):
        s = book_state()
        with self.assertRaises(ValueError):
            point(s, (), 5)                    # time given while nodes carry none
        with self.assertRaises(ValueError):
            point(s, (), None, TIME)
        s, _ = point(s, (), 100, TIME)
        with self.assertRaises(R.NodeInvalid):
            point(s, (), 99, TIME)             # below the parent's time
        point(s, (), 100, TIME)

    def test_f6_waiting_reference_never_seen(self):
        s = configure(book_state(), 0, 3)
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.WAITING)      # R present now, never before
        self.assertEqual(slot_orders(s), [])
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.ACTIVE)

    def test_f6_waiting_reference_absent_now(self):
        s = self.ready()
        R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))  # remove the only outside ask
        self.assertIsNone(R.outside_mid(s.market))
        s, res = point(s)
        self.assert_withdrawn(s, R.WAITING)

    def test_f6_each_reference_kind(self):
        # oracle: always waiting
        s = configure(book_state(), 0, 3, guard(ref=R.REF_ORACLE))
        s = warm(s)
        s, res = point(s, [entry(s, 0, bids=((500, 2),))])
        self.assertEqual(res.statuses[0], R.WAITING)
        # last fill: waiting until a fill, then a point to see it twice
        s = configure(book_state(), 0, 3, guard(ref=R.REF_LAST_FILL))
        s = warm(s)
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.WAITING)
        limit(s, 4, BID, 510, 1)
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.WAITING)
        s, res = point(s, [entry(s, 0, bids=((505, 2),))])
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [(BID, 505, 2)])

    def test_f7_jump_latches_and_clears(self):
        s = self.ready(guard(jump_bound=5))
        limit(s, 4, BID, 509, 1)            # mid 505 -> 509: within 5
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.ACTIVE)
        R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))
        limit(s, 5, ASK, 530, 1)            # mid (509+530)//2 = 519: |519-509| = 10 > 5
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.LATCHED_JUMP)
        self.assert_withdrawn(s, R.LATCHED_JUMP)
        # stays latched even when the reference holds still
        s, res = point(s, [entry(s, 0, bids=((520, 1),))])
        self.assertEqual(res.statuses[0], R.LATCHED_JUMP)
        self.assertEqual(slot_orders(s), [])
        # a SLOT_GUARD (or SLOT_ACTIVATE) clears the latch
        R.apply_slot_request(s, 3, R.SLOT_ACTIVATE, R.body_activate(0, 20, MODEL_A))
        s, res = point(s, [entry(s, 0, bids=((520, 1),))])
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [(BID, 520, 1)])

    def test_f7_jump_at_point_after_update_still_latches(self):
        s = self.ready(guard(jump_bound=5))
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 10, guard(jump_bound=5).encode()))
        limit(s, 6, BID, 509, 1)
        limit(s, 6, ASK, 600, 1)
        limit(s, 7, BID, 510, 5)            # takes the outside ask; mid (509+600)//2 = 554
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.LATCHED_JUMP)

    def test_jump_bound_edge(self):
        s = self.ready(guard(jump_bound=4))
        limit(s, 4, BID, 508, 1)            # mid 505 -> 509: |4| <= 4
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.ACTIVE)
        limit(s, 5, ASK, 520, 1)
        R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))
        # mid (508+520)//2 = 514: |514-509| = 5 > 4
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.LATCHED_JUMP)

    def test_f8_wrong_model_entry_ignored_resting_reguarded(self):
        s = self.ready()
        s, res = point(s, [entry(s, 0, bids=((501, 9),), model=MODEL_B)])
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [(BID, 500, 2), (ASK, 510, 2)])
        self.assertEqual(res.changed, [])

    def test_f8_max_age_positions(self):
        s = self.ready(guard(max_age=2))
        base = s.market.executed
        limit(s, 4, BID, 400, 1)
        limit(s, 4, BID, 401, 1)            # parent position = base + 2
        s, _ = point(s, [entry(s, 0, bids=((499, 1),), input_position=base)])
        self.assertEqual(slot_orders(s, 0)[0], (BID, 499, 1))      # age 2 <= 2: used
        limit(s, 4, BID, 402, 1)
        p = s.market.executed
        limit(s, 4, BID, 403, 1)
        limit(s, 4, BID, 404, 1)
        limit(s, 4, BID, 405, 1)
        s, _ = point(s, [entry(s, 0, bids=((498, 1),), input_position=p)])  # age 3: ignored
        self.assertEqual(slot_orders(s, 0)[0], (BID, 499, 1))

    def test_f8_max_age_zero(self):
        s = self.ready(guard(max_age=0))
        s, _ = point(s, [entry(s, 0, bids=((498, 1),))])
        self.assertEqual(slot_orders(s, 0), [(BID, 498, 1)])
        s, _ = point(s, [entry(s, 0, bids=((497, 1),), input_position=s.market.executed - 1)])
        self.assertEqual(slot_orders(s, 0), [(BID, 498, 1)])

    def test_f8_max_age_time(self):
        g = guard(flags=R.FLAG_ENABLED | R.FLAG_TIME_UNIT, lapse=10**6, max_age=100)
        s = configure(book_state(), 0, 3, g, t=1000, rules=TIME)
        s = warm(s, 1000, TIME)
        s, _ = point(s, [entry(s, 0, bids=((500, 1),), input_time=900)], 1000, TIME)
        self.assertEqual(slot_orders(s), [(BID, 500, 1)])
        s, _ = point(s, [entry(s, 0, bids=((499, 1),), input_time=899)], 1000, TIME)   # 101 old
        self.assertEqual(slot_orders(s), [(BID, 500, 1)])
        s, _ = point(s, [entry(s, 0, bids=((499, 1),), input_time=1001)], 1000, TIME)  # future
        self.assertEqual(slot_orders(s), [(BID, 500, 1)])

    def test_f9_withdraw_flag(self):
        s = self.ready()
        s, res = point(s, [entry(s, 0, bids=((499, 1),), withdraw=True)])
        self.assertEqual(res.statuses[0], R.ACTIVE)
        self.assertEqual(slot_orders(s), [])
        s, _ = point(s, [entry(s, 0, bids=((499, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 499, 1)])

    def test_failsafe_order_first_applies(self):
        # disabled and lapsed and no model: DISABLED wins (F3 before F4, F5)
        s = book_state()
        R.assign_slot(s, 0, 3)
        R.apply_slot_request(s, 3, R.SLOT_GUARD, R.body_guard(0, 1, guard(flags=0, lapse=1).encode()))
        s = warm(s)
        s, res = point(s)
        self.assertEqual(res.statuses[0], R.DISABLED)

    def test_reguard_withdraws_resting_outside_band(self):
        s = configure(book_state(bids=((1, 500, 5),), asks=((2, 510, 5),)), 0, 3, guard(band=6, jump_bound=50))
        s = warm(s)
        s, _ = point(s, [entry(s, 0, bids=((501, 1),), asks=((509, 1),))])
        self.assertEqual(slot_orders(s), [(BID, 501, 1), (ASK, 509, 1)])
        limit(s, 4, ASK, 520, 1)
        R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))   # mid (500+520)//2 = 510
        s, res = point(s)                 # no entry: resting re-guarded; bid 501 is 9 away
        self.assertEqual(slot_orders(s), [(ASK, 509, 1)])
        self.assertEqual(res.changed[0][0], 0)

    def test_reguard_off_keeps_resting(self):
        rules = Rules(reguard_every_point=False)
        s = configure(book_state(), 0, 3, guard(band=6, jump_bound=50), rules=rules)
        s = warm(s, rules=rules)
        s, _ = point(s, [entry(s, 0, bids=((501, 1),))], rules=rules)
        limit(s, 4, ASK, 520, 1)
        R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))
        s, _ = point(s, rules=rules)
        self.assertEqual(slot_orders(s), [(BID, 501, 1)])


if __name__ == "__main__":
    unittest.main()
