#!/usr/bin/env python3
"""Independent model of agreed time on market nodes and prompt carry of due imports
(docs/consensus.md, "Node time").

What it models: the b1t node id (format B with the node's time bound in), the node's
wire bytes with `time` last, the voter's time verdict (spec 1.1, in its order and
strictness), the replay check (monotonicity only, never a clock), the leader's stamp,
and the carry rule (spec 3) over a validator's host-posted ring rows.

Plain hashlib and struct. It never consumes a hash the GPU produced.

    python3 tests/node_time_model.py            check tests/node_time_vectors.json and run the tests
    python3 tests/node_time_model.py --write    rewrite the vectors (the recorded command)
"""
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import format_b_model as fb  # noqa: E402
from format_b_model import domain, sha  # noqa: E402

VECTORS = HERE / "node_time_vectors.json"

NODE_ID_B1T = domain("amoeba/tensor/prefix/b1t")
SUNSET_MARK = domain("amoeba/tensor/sunset-node/v1")
SLOT_NODE = domain("amoeba/tensor/slot-node/v1")
assert SUNSET_MARK == fb.SUNSET_MARK and SLOT_NODE == fb.SLOT_NODE

U64_MAX = 2 ** 64 - 1

# settle/settle.cuh: OP_CLOSE = 3, OP_SETTLE = 4; PHASE_OPEN = 0, PHASE_CLOSED = 1, PHASE_FINAL = 2.
OP_CLOSE, OP_SETTLE = 3, 4
OP_ORACLE_PRICE = 5   # settle/chain.cuh
PHASE_OPEN, PHASE_CLOSED, PHASE_FINAL = 0, 1, 2


# ---- The node id and the wire (spec 1) -------------------------------------------

def node_id_b1t(genesis, market, view, position, time, parent, events, state, sunset=0, slots=None):
    data = NODE_ID_B1T + genesis + struct.pack("<IQQQ", market, view, position, time)
    data += parent + events + state
    if sunset:
        data += SUNSET_MARK + struct.pack("<I", sunset)
    if slots is not None:
        data += SLOT_NODE + slots
    return sha(data)


class NodeT:
    """format_b_model.Node with the node's time (ms since the Unix epoch, UTC, of its start)."""
    __slots__ = ("market", "view", "first", "count", "time", "parent", "events", "state", "sunset", "slots",
                 "id")

    def __init__(self, genesis, market, view, first, leaves, time, parent, state, sunset=0, slots=None):
        self.market, self.view, self.first, self.count = market, view, first, len(leaves)
        self.time = time
        self.parent, self.state, self.sunset, self.slots = parent, state, sunset, slots
        self.events = fb.node_events_root(genesis, market, first, len(leaves), fb.tree_hash(leaves))
        self.id = node_id_b1t(genesis, market, view, self.position, time, parent, self.events, state, sunset,
                              slots)

    @property
    def position(self):
        return self.first + self.count - 1


def node_encode(node, slots_on):
    """protocol/codec.cuh encode(Node) with `time` appended last (spec 1: after sunset,
    after slots when slots are on)."""
    data = struct.pack("<IQQ", node.market, node.view, node.position)
    data += node.parent + node.events + node.state + node.id + struct.pack("<I", node.sunset)
    if slots_on:
        data += node.slots if node.slots is not None else bytes(32)
    return data + struct.pack("<Q", node.time)


# ---- Time verdicts (spec 1.1) ----------------------------------------------------

@dataclass(frozen=True)
class TimeParams:
    tolerance_ms: int = 500
    transit_ms: int = 1000
    carry_allowance_ms: int = 5000


DEFAULT_PARAMS = TimeParams()
REFUSE_BELOW_PARENT, NO_CLOCK, REFUSE_LATE, HOLD_EARLY, OK = (
    "REFUSE_BELOW_PARENT", "NO_CLOCK", "REFUSE_LATE", "HOLD_EARLY", "OK")
REFUSE_OVERDUE = "REFUSE_OVERDUE"


def time_verdict(t, parent_t, arrival_ms, now_ms, fresh, params=DEFAULT_PARAMS):
    """A live voter's check, in the spec's order; the first rule that applies decides."""
    if t < parent_t:
        return REFUSE_BELOW_PARENT                                        # rule 1
    if not fresh:
        return NO_CLOCK                                                   # rule 2: no vote
    if arrival_ms > t + params.tolerance_ms + params.transit_ms:
        return REFUSE_LATE                                                # rule 3 (strict)
    if t > now_ms + params.tolerance_ms:
        return HOLD_EARLY                                                 # rule 4 (strict)
    return OK


def replay_check(t, parent_t):
    """Replay, recovery, catch-up and certified paths: rule 1 only, never a clock."""
    return t >= parent_t


def leader_stamp(clock_ms, parent_t):
    return max(clock_ms, parent_t)


# ---- Prompt carry (spec 3) -------------------------------------------------------

@dataclass(frozen=True)
class Row:
    op: int
    n: int
    posted_ms: int
    due_ms: int = 0           # OP_CLOSE: the expiry in ms; 0 otherwise
    value: int = 0            # the row's value (price rows: the oracle value)

    @property
    def due(self):
        return max(self.posted_ms, self.due_ms)


def pending(row, phase, record_n):
    """Would the row still apply to the parent's state (spec 3.1)."""
    if row.op == OP_CLOSE:
        return phase == PHASE_OPEN
    if row.op == OP_SETTLE:
        return phase == PHASE_CLOSED and row.n == record_n
    return False


def price_pending(rows, phase, price):
    """With maker slots (price = (price_n, oracle_tick or None, tick(value))): the NEWEST
    price row (rows oldest first) is pending while Open and no close row is held, above
    the last price position imported, with a tick the parent's reference does not hold
    (what the leader pools). Without slots (price None) price rows are never pending."""
    if price is None or phase != PHASE_OPEN or any(r.op == OP_CLOSE for r in rows):
        return None
    prices = [r for r in rows if r.op == OP_ORACLE_PRICE]
    if not prices:
        return None
    newest = prices[-1]
    price_n, oracle_tick, tick = price
    if newest.n > price_n and (oracle_tick is None or tick(newest.value) != oracle_tick):
        return newest
    return None


def carry_verdict(rows, phase, record_n, node_time, carries_import, params=DEFAULT_PARAMS, price=None):
    if carries_import:
        return OK             # judged as today (same row admit / none hold / other refuse): not modelled here
    for row in rows:
        if pending(row, phase, record_n) and node_time > row.due + params.carry_allowance_ms:
            return REFUSE_OVERDUE
    row = price_pending(rows, phase, price)
    if row is not None and node_time > row.due + params.carry_allowance_ms:
        return REFUSE_OVERDUE
    return OK


# ---- Vectors ---------------------------------------------------------------------

GENESIS, PARENT, EVENTS, STATE, SLOTS = (bytes([b]) * 32 for b in (0xA5, 0x11, 0x22, 0x33, 0x44))
MARKET, VIEW, POSITION = 7, 3, 41
TIMES = [0, 1, 1763400000000, U64_MAX]

# (t, parent_t, arrival, now, fresh) with the defaults (tol 500, transit 1000).
VERDICT_CASES = [
    (1000, 1000, 1000, 1000, True),      # t = p: OK
    (999, 1000, 1000, 1000, True),       # t < p: refuse
    (999, 1000, 10**9, 0, False),        # rule 1 before rule 2
    (1000, 900, 1000, 1000, False),      # no clock
    (1000, 900, 99999, 0, False),        # no clock before late/early
    (1000, 900, 2500, 1000, True),       # arrival = t + tol + transit: OK
    (1000, 900, 2501, 1000, True),       # one ms late: refuse
    (1000, 900, 2501, 0, True),          # late before early
    (1500, 900, 1000, 1000, True),       # t = now + tol: OK
    (1501, 900, 1000, 1000, True),       # one ms early: hold
    (1501, 900, 1000, 1001, True),       # held, the clock advanced: OK
]

# (rows [(op, n, posted, due)], phase, record_n, node_time, carries_import)
CARRY_CASES = [
    ([(OP_CLOSE, 0, 1000, 10000)], PHASE_OPEN, 0, 15000, False),
    ([(OP_CLOSE, 0, 1000, 10000)], PHASE_OPEN, 0, 15001, False),
    ([(OP_CLOSE, 0, 1000, 10000)], PHASE_OPEN, 0, 15001, True),
    ([(OP_CLOSE, 0, 1000, 10000)], PHASE_CLOSED, 2, 99999, False),
    ([(OP_SETTLE, 2, 20000, 0)], PHASE_CLOSED, 2, 25001, False),
    ([(OP_SETTLE, 2, 20000, 0)], PHASE_CLOSED, 3, 25001, False),
    ([(OP_SETTLE, 2, 20000, 0)], PHASE_OPEN, 2, 25001, False),
    ([(OP_SETTLE, 2, 20000, 0)], PHASE_FINAL, 2, 25001, False),
]


def examples():
    nodes = []
    for time in TIMES:
        for sunset, slots in ((0, None), (1, None), (0, SLOTS), (1, SLOTS)):
            nid = node_id_b1t(GENESIS, MARKET, VIEW, POSITION, time, PARENT, EVENTS, STATE, sunset, slots)
            nodes.append({"time": time, "sunset": sunset, "slots": None if slots is None else slots.hex(),
                          "id": nid.hex()})
    verdicts = [{"t": t, "parent_t": p, "arrival_ms": a, "now_ms": c, "fresh": f,
                 "verdict": time_verdict(t, p, a, c, f)} for t, p, a, c, f in VERDICT_CASES]
    carries = [{"rows": [list(r) for r in rows], "phase": ph, "record_n": n, "node_time": t, "carries_import": ci,
                "verdict": carry_verdict([Row(*r) for r in rows], ph, n, t, ci)}
               for rows, ph, n, t, ci in CARRY_CASES]
    return {
        "inputs": {"genesis": GENESIS.hex(), "market": MARKET, "view": VIEW, "position": POSITION,
                   "parent": PARENT.hex(), "events": EVENTS.hex(), "state": STATE.hex()},
        "params": {"tolerance_ms": 500, "transit_ms": 1000, "carry_allowance_ms": 5000},
        "node_ids": nodes,
        "time_verdicts": verdicts,
        "carry_verdicts": carries,
    }


# ---- The actor (protocol/actor.cuh time_judge, drive, the lead gate) --------------

class Voter:
    """One validator's live-proposal handling: the clock at FIRST arrival kept by node
    id (over holds, retransmissions and an import hold's retry); an EARLY proposal
    held and retried once now + tol >= t; NO_CLOCK = no vote, nothing held; refusals
    (below the parent, late, an overdue import omitted) drop it. Returns the action
    'stage' | 'hold' | 'no_vote' | 'refuse'."""

    def __init__(self, params=DEFAULT_PARAMS):
        self.p, self.first_id, self.first_ms, self.held = params, None, 0, None
        self.voted = []

    def judge(self, node_id, t, parent_t, now, fresh, rows=(), phase=PHASE_OPEN, record_n=0, carries=False):
        if fresh and node_id != self.first_id:
            self.first_id, self.first_ms = node_id, now
        v = time_verdict(t, parent_t, self.first_ms, now, fresh, self.p)
        if v in (REFUSE_BELOW_PARENT, REFUSE_LATE):
            return "refuse"
        if v == NO_CLOCK:
            return "no_vote"
        if v == HOLD_EARLY:
            self.held = (node_id, t, parent_t, rows, phase, record_n, carries)
            return "hold"
        if carry_verdict(list(rows), phase, record_n, t, carries, self.p) == REFUSE_OVERDUE:
            return "refuse"
        self.voted.append(node_id)
        return "stage"

    def drive(self, now, fresh):
        """The retry: once the clock has reached the held node's time less the tolerance."""
        if self.held and fresh and now + self.p.tolerance_ms >= self.held[1]:
            node_id, t, parent_t, rows, phase, n, carries = self.held
            self.held = None
            return self.judge(node_id, t, parent_t, now, fresh, rows, phase, n, carries)
        return None


def leads(stamp_fresh):
    """A leader proposes only on a stream stamped with a fresh clock."""
    return stamp_fresh


class Leader:
    """The leader's stream (actor.cuh base_stream, slot_stream_start, execution_step's
    re-stamp, drive's age cut; record section 8 item 1). A stream opens on its parent at
    stamp = max(clock, parent time) and runs the placement point at that stamp (`point`:
    (parent state, t) -> state). At each step (execution_step's head), an EMPTY stream
    whose stamp is transit/2 old by the clock is opened again on the same parent with a
    fresh stamp (never below the old one), so the placement point runs again at the new
    time. A stream with events keeps its stamp and is cut (proposed) once its stamp is
    that old, whatever its size."""

    def __init__(self, parent_state, parent_t, clock, point=lambda state, t: state, params=DEFAULT_PARAMS):
        self.p, self.point, self.parent_state, self.parent_t = params, point, parent_state, parent_t
        self.restamps, self.t = 0, None
        self._open(clock)

    def _open(self, clock):
        t = leader_stamp(clock, self.parent_t)
        self.t = t if self.t is None else max(t, self.t)
        self.state, self.events = self.point(self.parent_state, self.t), []

    def aged(self, clock):
        return clock > self.t and clock - self.t >= self.p.transit_ms // 2

    def restamp(self, clock):
        if self.events:
            raise ValueError("a stream with events is never re-stamped")
        self._open(clock)
        self.restamps += 1

    def step(self, clock):
        if not self.events and self.aged(clock):
            self.restamp(clock)

    def execute(self, clock, event, apply=lambda state, event, t: state):
        self.step(clock)
        self.state = apply(self.state, event, self.t)
        self.events.append(event)

    def must_cut(self, clock):
        return bool(self.events) and self.aged(clock)

    def new_view(self, clock):
        """A view's start with a kept stream (its tail ran past the cut while the last
        view was decided): carried only while its stamp is younger than transit/2;
        otherwise opened again on the parent with a fresh stamp, and its events go back
        to the pool (returned, to run again in order)."""
        if not self.aged(clock):
            return []
        back, self.events = self.events, []
        self._open(clock)
        return back

    def stale(self, clock):
        """The stream's stamp is already beyond tolerance + transit by this clock: a node
        with it is refused as late by every voter whose clock agrees (time_verdict's LATE
        rule with arrival >= clock)."""
        return clock > self.t and clock - self.t > self.p.tolerance_ms + self.p.transit_ms

    def new_view_stale(self, clock):
        """A view's start of THIS leader with a kept stream (actor.cuh base_stream under
        TC_NODE_TIME, record section 8 item 1c): carried unless its stamp is already past
        tolerance + transit by the leader's clock (then it can only be refused); a stale
        one is opened again on the parent with a fresh stamp and its events go back to the
        pool (returned, to run again in order). The transit/2 rule (new_view) fired at
        every view and was reverted (rt10); this threshold drops only a node that cannot
        be voted."""
        if not self.stale(clock):
            return []
        back, self.events = self.events, []
        self._open(clock)
        return back


# ---- Tests -----------------------------------------------------------------------

def tests():
    count = 0

    def ok(condition, what):
        nonlocal count
        assert condition, what
        count += 1

    P = DEFAULT_PARAMS
    v = time_verdict
    # rule 1, monotonic; equal allowed
    ok(v(100, 100, 100, 100, True) == OK, "t == parent accepted")
    ok(v(99, 100, 100, 100, True) == REFUSE_BELOW_PARENT, "t < parent refused")
    ok(v(99, 100, 100, 100, False) == REFUSE_BELOW_PARENT, "rule 1 precedes the clock")
    # rule 2
    ok(v(100, 0, 100, 100, False) == NO_CLOCK, "not fresh: no vote")
    ok(v(100, 0, 10**9, 0, False) == NO_CLOCK, "not fresh precedes late")
    # rule 4 edges
    ok(v(1500, 0, 1000, 1000, True) == OK, "t == now + tol accepted")
    ok(v(1501, 0, 1000, 1000, True) == HOLD_EARLY, "t == now + tol + 1 held")
    # rule 3 edges
    ok(v(1000, 0, 2500, 1000, True) == OK, "arrival == t + tol + transit accepted")
    ok(v(1000, 0, 2501, 1000, True) == REFUSE_LATE, "arrival one ms later refused")
    ok(v(10**6, 0, 10**6 + 1501, 0, True) == REFUSE_LATE, "late is checked before early")
    # hold, then accepted once the clock advances; arrival stays as first stamped
    t, a = 5000, 3000
    ok(v(t, 0, a, 3000, True) == HOLD_EARLY, "held at first")
    ok(v(t, 0, a, 4499, True) == HOLD_EARLY, "still held at c = t - tol - 1")
    ok(v(t, 0, a, 4500, True) == OK, "accepted once c >= t - tol")
    # custom params
    q = TimeParams(tolerance_ms=0, transit_ms=0)
    ok(v(10, 0, 10, 10, True, q) == OK and v(10, 0, 11, 10, True, q) == REFUSE_LATE
       and v(10, 0, 10, 9, True, q) == HOLD_EARLY, "zero tolerance")
    # replay never reads a clock
    ok(replay_check(100, 100) and replay_check(101, 100) and not replay_check(99, 100), "replay monotonic only")
    ok(replay_check(U64_MAX, 0), "replay accepts a time far ahead of any clock (the certificate is the evidence)")
    # leader stamp
    ok(leader_stamp(1000, 900) == 1000 and leader_stamp(900, 1000) == 1000, "stamp = max(clock, parent)")
    ok(v(leader_stamp(900, 1000), 1000, 900, 900, True) == OK, "a stamp on a parent up to tol ahead is accepted")

    # ids: time bound; domain separated from b1
    ids = {node_id_b1t(GENESIS, MARKET, VIEW, POSITION, t, PARENT, EVENTS, STATE) for t in TIMES}
    ok(len(ids) == len(TIMES), "the id changes when the time changes")
    for sunset, slots in ((0, None), (1, None), (0, SLOTS), (1, SLOTS)):
        node = NodeT(GENESIS, MARKET, VIEW, 40, [bytes(32), bytes([1]) * 32], 0, PARENT, STATE, sunset, slots)
        b1 = fb.Node(GENESIS, MARKET, VIEW, 40, [bytes(32), bytes([1]) * 32], PARENT, STATE, sunset, slots)
        ok(node.events == b1.events and node.position == b1.position, "same events root and position as b1")
        ok(node.id != fb.node_id(GENESIS, b1), "b1t id differs from b1 id for the same fields")
        ok(node.id == node_id_b1t(GENESIS, MARKET, VIEW, node.position, 0, PARENT, node.events, STATE, sunset,
                                  slots), "NodeT id is node_id_b1t of its fields")
    ok(node_id_b1t(GENESIS, 1, 2, 3, 4, PARENT, EVENTS, STATE, 1) !=
       node_id_b1t(GENESIS, 1, 2, 3, 4, PARENT, EVENTS, STATE, 0), "sunset bound")
    ok(node_id_b1t(GENESIS, 1, 2, 3, 4, PARENT, EVENTS, STATE, 0, SLOTS) !=
       node_id_b1t(GENESIS, 1, 2, 3, 4, PARENT, EVENTS, STATE, 0, None), "slots bound")
    # encoding
    node = NodeT(GENESIS, MARKET, VIEW, 41, [bytes(32)], 1763400000000, PARENT, STATE, 1, SLOTS)
    off = node_encode(node, False)
    on = node_encode(node, True)
    ok(len(off) == 4 + 8 + 8 + 4 * 32 + 4 + 8 == 160, "encoding length, slots off")
    ok(len(on) == 160 + 32 == 192, "encoding length, slots on")
    ok(struct.unpack_from("<Q", off, len(off) - 8)[0] == node.time and
       struct.unpack_from("<Q", on, len(on) - 8)[0] == node.time, "time last")
    ok(struct.unpack_from("<Q", off, 4)[0] == VIEW and off[:152] == on[:152], "earlier offsets unchanged")
    ok(on[152:184] == SLOTS and off[148:152] == struct.pack("<I", 1), "sunset then slots then time")

    # carry
    close = Row(OP_CLOSE, 0, posted_ms=1000, due_ms=10000)
    ok(close.due == 10000, "a close row posted before expiry is due at expiry")
    late_post = Row(OP_CLOSE, 0, posted_ms=12000, due_ms=10000)
    ok(late_post.due == 12000, "a close row posted after expiry is due when posted")
    cv = carry_verdict
    ok(cv([close], PHASE_OPEN, 0, 10000 + P.carry_allowance_ms, False) == OK, "within the allowance")
    ok(cv([close], PHASE_OPEN, 0, 10001 + P.carry_allowance_ms, False) == REFUSE_OVERDUE, "one ms past refused")
    ok(cv([close], PHASE_OPEN, 0, 10**12, True) == OK, "carrying an import is judged as today")
    ok(cv([late_post], PHASE_OPEN, 0, 17000, False) == OK and
       cv([late_post], PHASE_OPEN, 0, 17001, False) == REFUSE_OVERDUE, "due from posting when posted late")
    ok(not pending(close, PHASE_CLOSED, 0) and not pending(close, PHASE_FINAL, 0), "close not pending once Closed")
    ok(cv([close], PHASE_CLOSED, 0, 10**12, False) == OK, "no refusal for a close already applied")
    settle = Row(OP_SETTLE, 2, posted_ms=20000)
    ok(pending(settle, PHASE_CLOSED, 2), "settle pending at its n")
    ok(not pending(settle, PHASE_CLOSED, 3) and not pending(settle, PHASE_OPEN, 2)
       and not pending(settle, PHASE_FINAL, 2), "settle pending only Closed at its n")
    ok(not pending(Row(1, 0, 0), PHASE_OPEN, 0) and not pending(Row(5, 0, 0), PHASE_CLOSED, 0),
       "other ops never pending")
    ok(cv([Row(1, 0, 0)], PHASE_OPEN, 0, 10**12, False) == OK, "price rows not covered without slots")
    tk = lambda v: v // 10
    pr = Row(OP_ORACLE_PRICE, 7, posted_ms=1000, value=5050)
    ok(cv([pr], PHASE_OPEN, 0, 6001, False, price=(6, 504, tk)) == REFUSE_OVERDUE, "slots: a new price overdue: refused")
    ok(cv([pr], PHASE_OPEN, 0, 6000, False, price=(6, 504, tk)) == OK, "slots: a new price within the allowance")
    ok(cv([pr], PHASE_OPEN, 0, 6001, False, price=(7, 504, tk)) == OK, "slots: its position imported already")
    ok(cv([pr], PHASE_OPEN, 0, 6001, False, price=(6, 505, tk)) == OK, "slots: its tick held already (the leader pools nothing)")
    ok(cv([pr], PHASE_OPEN, 0, 6001, False, price=(6, None, tk)) == REFUSE_OVERDUE, "slots: no reference yet")
    ok(cv([pr, Row(OP_ORACLE_PRICE, 8, 9000, value=5040)], PHASE_OPEN, 0, 6001, False, price=(6, 504, tk)) == OK,
       "slots: only the newest price row (here the reference's tick, due later)")
    ok(cv([pr, Row(OP_CLOSE, 0, 9000)], PHASE_OPEN, 0, 6001, False, price=(6, 504, tk)) == OK,
       "slots: a close row held: the price is not pending (the close is)")
    ok(cv([pr], PHASE_CLOSED, 0, 6001, False, price=(6, None, tk)) == OK, "slots: not while Closed")
    # two due rows: close then settle at n; a node at Open refuses on the close only
    two = [close, Row(OP_SETTLE, 1, posted_ms=11000)]
    ok(cv(two, PHASE_OPEN, 0, 15000, False) == OK, "two rows, both within")
    ok(cv(two, PHASE_OPEN, 0, 15001, False) == REFUSE_OVERDUE, "two rows: the close overdue")
    ok(cv(two, PHASE_CLOSED, 1, 16000, False) == OK, "after the close: settle within")
    ok(cv(two, PHASE_CLOSED, 1, 16001, False) == REFUSE_OVERDUE, "after the close: settle overdue")
    ok(cv(two, PHASE_CLOSED, 1, 16001, True) == OK, "the next node carrying the settle")
    ok(cv(two, PHASE_FINAL, 1, 10**12, False) == OK, "nothing pending once Final")
    ok(cv([], PHASE_OPEN, 0, U64_MAX, False) == OK, "an empty ring never refuses")
    # the actor: held then voted; first arrival kept; late refused; overdue omitted; no clock
    v = Voter()
    ok(v.judge(b"a", 10_700, 9_000, 10_000, True) == "hold", "700 ms early: held")
    ok(v.drive(10_100, True) is None and v.held, "still early 100 ms on: still held")
    ok(v.drive(10_200, True) == "stage" and v.voted == [b"a"], "clock reached t - tol: retried and voted")
    v = Voter()
    ok(v.judge(b"b", 10_000, 9_000, 11_400, True) == "stage", "arrival 1,400 ms after t: voted")
    ok(v.judge(b"b", 10_000, 9_000, 20_000, True) == "stage", "a retransmission judged late still uses the first arrival")
    ok(v.judge(b"c", 10_000, 9_000, 11_501, True) == "refuse", "arrival 1,501 ms after t: refused as late")
    v = Voter()
    ok(v.judge(b"d", 10_000, 9_000, 10_000, False) == "no_vote" and v.held is None, "no fresh clock: no vote, nothing held")
    ok(v.drive(10_000, False) is None, "no clock: nothing retried")
    close = [Row(OP_CLOSE, 0, posted_ms=1_000)]
    ok(Voter().judge(b"e", 6_001, 5_000, 6_001, True, close) == "refuse", "an overdue close omitted: refused")
    ok(Voter().judge(b"f", 6_001, 5_000, 6_001, True, close, carries=True) == "stage", "the next node carrying it: voted")
    ok(Voter().judge(b"g", 6_000, 5_000, 6_000, True, close) == "stage", "omitted within the allowance: voted")
    v = Voter()
    ok(v.judge(b"h", 7_000, 5_000, 6_000, True, close) == "hold", "early AND overdue: held first (rule 4 before the carry rule)")
    ok(v.drive(6_500, True) == "refuse", "then refused once the clock passes")
    ok(leads(True) and not leads(False), "a stale stamp does not lead")

    # The stamp's age (section 8 item 1): an idle market for 10 s, then one order.
    P = DEFAULT_PARAMS; T0 = 1_763_400_000_000; limit = P.tolerance_ms + P.transit_ms
    def idle_then_order(restamping):
        lead = Leader("S", T0 - 1_000, T0)
        stamps = [lead.t]
        for clock in range(T0, T0 + 10_000, 50):           # drive's turns while idle
            if restamping: lead.step(clock)
            stamps.append(lead.t)
        clock = T0 + 10_000
        if restamping: lead.execute(clock, "order")
        else: lead.events.append("order")
        age_at_event = clock - lead.t
        arrival = clock + 30                                 # its proposal reaches a voter
        return lead, stamps, age_at_event, Voter().judge(b"n", lead.t, T0 - 1_000, arrival, True)
    lead, stamps, age, action = idle_then_order(True)
    ok(age < P.transit_ms // 2, "the node carrying the order after 10 s idle is stamped within transit/2 of its first event")
    ok(action == "stage", "no voter refuses it")
    ok(all(b >= a for a, b in zip(stamps, stamps[1:])), "the stamp never decreases over the re-stamps")
    ok(lead.restamps >= 10_000 // (P.transit_ms // 2) - 1, "an idle leader re-stamps about every transit/2")
    _, _, age0, action0 = idle_then_order(False)
    ok(age0 >= 10_000 - 1 and action0 == "refuse", "without the re-stamp the same node is refused as late")
    # Re-stamping cannot move a node's time backwards, nor touch a node with events.
    lead = Leader("S", T0 + 400, T0)                         # parent stamped 400 ms ahead
    ok(lead.t == T0 + 400, "stamp = parent's time when the clock is behind it")
    lead.restamp(T0 + 100)
    ok(lead.t == T0 + 400, "a re-stamp on a clock behind the stamp keeps the stamp")
    lead = Leader("S", T0 - 1_000, T0)
    lead.restamp(T0 + 700)
    lead.restamp(T0 + 600)                                   # a clock that stepped back
    ok(lead.t == T0 + 700, "a re-stamp never moves the time backwards")
    lead.execute(T0 + 800, "a")
    try:
        lead.restamp(T0 + 5_000); ok(False, "a stream with events is re-stamped")
    except ValueError:
        ok(lead.events == ["a"] and lead.t == T0 + 700, "a stream with events is never re-stamped (its order and stamp kept)")
    lead.step(T0 + 5_000)
    ok(lead.events == ["a"] and lead.t == T0 + 700, "a step on an aged stream with events does not re-stamp it")
    ok(not lead.must_cut(T0 + 700 + P.transit_ms // 2 - 1) and lead.must_cut(T0 + 700 + P.transit_ms // 2),
       "a stream with events is cut once its stamp is transit/2 old, whatever its size")
    ok(not Leader("S", T0 - 1_000, T0).must_cut(T0 + 5_000), "an empty stream is never cut for age (it is re-stamped)")
    # A kept tail from a cut, proposed only once the previous view is decided.
    lead = Leader("S", T0 - 1_000, T0)
    lead.execute(T0 + 10, "x"); lead.execute(T0 + 20, "y")
    ok(lead.new_view(T0 + 300) == [] and lead.events == ["x", "y"] and lead.t == T0, "a young kept tail is carried")
    back = lead.new_view(T0 + 900)
    ok(back == ["x", "y"] and lead.events == [] and lead.t == T0 + 900, "an aged kept tail is not carried: fresh stamp, its events back to the pool in order")
    # Record 8 item 1c: a kept tail is carried at this leader's new view unless its stamp
    # is already past tolerance + transit (the rt10 transit/2 rule above is not the device's).
    bound = P.tolerance_ms + P.transit_ms
    lead = Leader("S", T0 - 1_000, T0)
    lead.execute(T0 + 10, "x"); lead.execute(T0 + 20, "y")
    ok(lead.new_view_stale(T0 + P.transit_ms) == [] and lead.events == ["x", "y"] and lead.t == T0,
       "an aged (transit/2) but not stale kept tail is carried with its stamp")
    ok(lead.new_view_stale(T0 + bound) == [] and lead.t == T0, "a kept tail exactly tolerance + transit old is carried (not late)")
    ok(time_verdict(T0, T0 - 1_000, T0 + bound, T0 + bound, True, P) == OK, "and a voter at that clock does not refuse it")
    ok(time_verdict(T0, T0 - 1_000, T0 + bound + 1, T0 + bound + 1, True, P) == REFUSE_LATE,
       "one ms later every voter whose clock agrees refuses it as late")
    back = lead.new_view_stale(T0 + bound + 1)
    ok(back == ["x", "y"] and lead.events == [] and lead.t == T0 + bound + 1,
       "a stale kept tail is not carried: fresh stamp, its events back to the pool in order")
    for e in back: lead.execute(T0 + bound + 2, e)
    ok(lead.events == ["x", "y"] and time_verdict(lead.t, T0 - 1_000, T0 + bound + 50, T0 + bound + 50, True, P) == OK,
       "re-executed under the fresh stamp, the node is voted")
    # 12,126 ms (record 6.4, run t7) under the rig's genesis (500, 3,000, 5,000): stale.
    rig = TimeParams(500, 3_000, 5_000)
    lead = Leader("S", T0 - 1_000, T0, params=rig); lead.execute(T0 + 5, "z")
    ok(lead.new_view_stale(T0 + 12_126) == ["z"] and lead.t == T0 + 12_126, "the measured 12,126 ms carried stamp is dropped")
    # Cut at transit/2 and arriving within the rest of the allowance: never late.
    ok(time_verdict(T0, T0 - 1, T0 + P.transit_ms // 2 + P.tolerance_ms + P.transit_ms // 2, T0 + 900, True, P) == OK,
       "a node cut at transit/2 old has tol + transit/2 left for its transit")
    return count


def main():
    values = examples()
    text = json.dumps(values, indent=1, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--write"]:
        VECTORS.write_text(text)
    elif sys.argv[1:]:
        raise SystemExit("usage: node_time_model.py [--write]")
    else:
        assert VECTORS.read_text() == text, "node time vectors differ from the independent examples"
    n = tests()
    print(f"node time model: vectors match, {n} checks passed")
    print("PASS")


if __name__ == "__main__":
    main()
