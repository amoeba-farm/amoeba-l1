#!/usr/bin/env python3
"""Independent check of the collateral rulebook's vectors.

Re-runs every case of tensor/model/vectors/collateral-v1.txt with a matcher
and collateral check written here from the specification
(tensor/release/docs/markets.md), not from the Rust model, and compares
every outcome, every final row, every free amount and the state hash. Then it
checks the reservation's closed form against enumeration of every fill on
random small books.
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

T = 1023
TICKS = 1024
VECTORS = Path(__file__).resolve().parent.parent / "model/vectors/collateral-v1.txt"
COLLATERAL_SHORT, MARKET_CLOSED = 15, 14
TOTAL_MAX = 1 << 62


def reserve(n, b, sb, a, sa):
    bid_gain = T * min(b, max(0, -n)) - sb
    ask_gain = sa - T * max(0, a - max(0, n))
    return max(0, -bid_gain, -ask_gain)


class Market:
    def __init__(self, k, vpt, lo, accounts, capacity):
        self.k, self.vpt, self.lo, self.capacity = k, vpt, lo, capacity
        self.rows = [[0, 0, 0, 0] for _ in range(accounts)]  # net, coll, sent, received
        self.book = {}  # (side, price) -> list of [position, account, remaining]
        self.fills = []  # exact FIFO fills from the last event
        self.phase, self.s, self.total, self.pos = 0, 0, 0, 0

    def aggregates(self, acct):
        g = [0, 0, 0, 0]
        for (side, price), q in self.book.items():
            for _, a, rem in q:
                if a == acct:
                    g[2 * side] += rem
                    g[2 * side + 1] += rem * price
        return g

    def free(self, acct):
        n, coll = self.rows[acct][0], self.rows[acct][1]
        b, sb, a, sa = self.aggregates(acct)
        return coll - self.k * (T * max(0, -n) + reserve(n, b, sb, a, sa))

    def live(self):
        return sum(len(q) for q in self.book.values())

    def copy(self):
        m = Market(self.k, self.vpt, self.lo, 0, self.capacity)
        m.rows = [list(r) for r in self.rows]
        m.book = {key: [list(o) for o in q] for key, q in self.book.items()}
        m.fills = self.fills.copy()
        m.phase, m.s, m.total, m.pos = self.phase, self.s, self.total, self.pos
        return m

    def limit(self, acct, side, price, qty, out):
        opp, rem = side ^ 1, qty
        while rem:
            prices = [p for (s, p), q in self.book.items() if s == opp and q]
            if not prices:
                break
            best = min(prices) if opp == 1 else max(prices)
            if (side == 0 and best > price) or (side == 1 and best < price):
                break
            q = self.book[(opp, best)]
            maker = q[0]
            take = min(rem, maker[2])
            self.fills.append((maker[0], maker[1], best, take))
            maker[2] -= take
            if maker[2] == 0:
                q.pop(0)
                if not q:
                    del self.book[(opp, best)]
            if maker[1] != acct:
                lots = take if side == 0 else -take
                self.rows[acct][0] += lots
                self.rows[acct][1] -= lots * best * self.k
                self.rows[maker[1]][0] -= lots
                self.rows[maker[1]][1] += lots * best * self.k
            rem -= take
            out[2] += 1
            out[3] += take
            out[5] += take * best
        if rem == 0:
            return
        if self.live() == self.capacity:
            out[1] = 11
            return
        self.book.setdefault((side, price), []).append([self.pos, acct, rem])
        out[4] = rem

    def apply(self, ev):
        self.pos += 1
        self.fills = []
        out = [0, 0, 0, 0, 0, 0]  # status reason fills filled rested notional
        reason = self.run(ev, out)
        if reason:
            out = [1, reason, 0, 0, 0, 0]
        return out

    def run(self, ev, out):
        op, args = ev[0], [int(x) for x in ev[1:]]
        accounts = len(self.rows)
        if op == "limit":
            acct, side, price, qty = args
            if acct >= accounts:
                return 5
            if side > 1:
                return 6
            if price >= TICKS:
                return 7
            if qty == 0:
                return 8
            if self.phase != 0:
                return MARKET_CLOSED
            after = self.copy()
            after.limit(acct, side, price, qty, out)
            if after.free(acct) < 0:
                return COLLATERAL_SHORT
            self.__dict__.update(after.__dict__)
            return 0
        if op == "cancel":
            acct, side, price, target = args
            if acct >= accounts:
                return 5
            if side > 1:
                return 6
            if price >= TICKS:
                return 7
            if self.phase != 0:
                return MARKET_CLOSED
            q = self.book.get((side, price), [])
            hit = [i for i, o in enumerate(q) if o[0] == target]
            if not hit:
                return 9
            if q[hit[0]][1] != acct:
                return 10
            out[4] = q.pop(hit[0])[2]
            if not q:
                del self.book[(side, price)]
            return 0
        if op in ("close", "settle"):
            if (op == "close" and self.phase != 0) or self.phase == 2:
                return MARKET_CLOSED
            out[4] = self.live()
            out[5] = sum(o[2] for q in self.book.values() for o in q)
            self.book = {}
            if op == "close":
                self.phase = 1
                return 0
            value = args[0]
            s = 0 if value <= self.lo else min((value - self.lo) * self.k // self.vpt, T * self.k)
            for r in self.rows:
                r[1] += r[0] * s
                r[0] = 0
            self.phase, self.s = 2, s
            return 0
        if op == "deposit":
            acct, outbound = args
            if acct >= accounts:
                return 5
            if self.phase != 0:
                return MARKET_CLOSED
            credit = max(0, outbound - self.rows[acct][3])
            if self.total + credit > TOTAL_MAX:
                return COLLATERAL_SHORT
            self.rows[acct][3] = max(self.rows[acct][3], outbound)
            self.rows[acct][1] += credit
            self.total += credit
            out[5] = credit
            return 0
        if op == "withdraw":
            acct, amount = args
            if acct >= accounts:
                return 5
            if amount == 0:
                return 8
            if amount > self.free(acct):
                return COLLATERAL_SHORT
            self.rows[acct][1] -= amount
            self.rows[acct][2] += amount
            self.total -= amount
            out[5] = amount
            return 0
        raise ValueError(op)

    def state_hash(self):
        b = bytearray()
        for n, coll, sent, rec in self.rows:
            b += struct.pack("<qqQQ", n, coll, sent, rec)
        for key in sorted(self.book):
            for pos, a, rem in self.book[key]:
                b += struct.pack("<QII", pos, a, rem)
        b += struct.pack("<BQQ", self.phase, self.s, self.total)
        return hashlib.sha256(b).hexdigest()


def check_vectors():
    lines = VECTORS.read_text().splitlines()
    k = vpt = lo = None
    m = None
    cases = events = 0
    for line in lines:
        if not line or line.startswith("#"):
            continue
        w = line.split()
        if w[0] == "terms":
            k, vpt, lo = map(int, w[1:])
        elif w[0] == "case":
            name = w[1]
            m = Market(k, vpt, lo, int(w[2]), int(w[3]))
            cases += 1
        elif w[0] == "genesis":
            m.rows[int(w[1])][1] += int(w[2])
            m.total += int(w[2])
        elif w[0] == "ev":
            bar = w.index("|")
            got = m.apply(w[1:bar])
            want = [int(x) for x in w[bar + 1:]]
            assert got == want, f"{name}: {line}: got {got}"
            events += 1
        elif w[0] == "row":
            i = int(w[1])
            want = [int(x) for x in w[2:]]
            got = m.rows[i] + m.aggregates(i) + [m.free(i)]
            assert got == want, f"{name}: row {i}: got {got}, want {want}"
            assert m.free(i) >= 0, f"{name}: row {i} free < 0"
        elif w[0] == "end":
            assert m.state_hash() == w[1], f"{name}: state hash"
        else:
            raise ValueError(line)
    assert cases >= 10 and events > 1000, (cases, events)
    return cases, events


def check_reserve_closed_form():
    rnd = random.Random(20261117)
    for _ in range(2000):
        split = rnd.randint(1, 1022)
        n = rnd.randint(-4, 4)
        orders = []
        for _ in range(rnd.randint(0, 3)):
            side = rnd.randint(0, 1)
            price = rnd.randint(0, split - 1) if side == 0 else rnd.randint(split, 1023)
            orders.append((side, price, rnd.randint(1, 3)))
        worst = 0

        def rec(i, nn, cash):
            nonlocal worst
            if i == len(orders):
                worst = min(worst, cash + T * (min(0, nn) - min(0, n)))
                return
            side, price, qty = orders[i]
            for x in range(qty + 1):
                rec(i + 1, nn + (x if side == 0 else -x), cash + (-x * price if side == 0 else x * price))

        rec(0, n, 0)
        b = sum(q for s, _, q in orders if s == 0)
        sb = sum(q * p for s, p, q in orders if s == 0)
        a = sum(q for s, _, q in orders if s == 1)
        sa = sum(q * p for s, p, q in orders if s == 1)
        assert reserve(n, b, sb, a, sa) == -worst, (n, orders)


def main():
    cases, events = check_vectors()
    check_reserve_closed_form()
    print(f"collateral vectors: {cases} cases, {events} events match; reserve closed form matches enumeration")


if __name__ == "__main__":
    sys.exit(main())
