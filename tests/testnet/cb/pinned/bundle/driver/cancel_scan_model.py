#!/usr/bin/env python3
"""Independent model for the cancel-scan experiment (tests/cancel_scan.cu).

Two things live here, both written from the market rules in kernels/tc.cuh and
from the design note, never from the device code under test:

1. `Book.apply`: the one-at-a-time matcher. This is the truth. It keeps each
   price level as a plain Python list, checks balances for signed 64-bit
   overflow before a limit order changes anything, and hashes the transcript and
   the state with hashlib.

2. `window_range`: the range rule. It matches a window of orders without
   stopping at cancels. On each price level every seller k gets three numbers
   known before any matching: its stock s, the buying that had reached this
   level when it joined (a, zero for sellers already there) and the buying that
   had reached this level when it left (c, infinite if it never left). With x
   the place where the seller ahead finished:

       start = max(x, a)        end = max(start, min(start + s, c))

   A buyer owns the stretch of buying [before, before + wanted) on that level
   and trades with every seller whose [start, end) overlaps it. Levels are
   taken best price first; what a buyer still wants at the next level is what
   the better levels left. `resolve="tree"` gets the same starts by merging the
   rules in pairs (lists of breakpoints), the way a device would.

   What the rule does not cover is decided here too, and falls back:
   - a resting order on the makers' side that could trade on arrival (it meets a
     resting order of the takers' side, old or left by an earlier taker in this
     window) ends the run: the window is cut there and a new run starts;
   - a window that might overflow a balance, and a run that might not find a
     free slot for every remainder, are matched one at a time.

Run `cancel_scan_model.py --selftest 20000` to compare the rule with the truth
on random windows. `windows()` and `pack()` build the vectors the GPU runner
uploads. The host never matches for the device: these are test vectors.
"""
import argparse
import hashlib
import random
import struct
import sys

TICKS, ORDERS, ACCOUNTS = 1024, 4096, 1024
BID, ASK = 0, 1
OP_LIMIT, OP_CANCEL = 1, 2
ACCEPTED, REJECTED = 0, 1
(OK, BAD_VERSION, BAD_FORMAT, BAD_MARKET, UNKNOWN_OP, BAD_ACCOUNT, BAD_SIDE, BAD_PRICE, BAD_QTY,
 NOT_FOUND, NOT_OWNER, REMAINDER_DROPPED, ARITHMETIC_OVERFLOW) = range(13)
I64_MAX, I64_MIN = (1 << 63) - 1, -(1 << 63)
MARKET = 7
STREAM_DOMAIN = b"amoeba/tensor/v0/market-stream".ljust(32, b"\0")
STATE_DOMAIN = b"amoeba/tensor/v1/market-state".ljust(32, b"\0")
LANES = 32  # one warp; also the largest window


def sha(data):
    return hashlib.sha256(data).digest()


class Tx:
    __slots__ = ("version", "op", "side", "flags", "market", "account", "price", "qty", "pad",
                 "nonce", "target", "reserved")

    def __init__(self, op, side, price, qty=0, account=0, target=0, nonce=0, market=MARKET,
                 version=0, flags=0, pad=0, reserved=(0, 0, 0)):
        self.version, self.op, self.side, self.flags = version, op, side, flags
        self.market, self.account, self.price, self.qty, self.pad = market, account, price, qty, pad
        self.nonce, self.target, self.reserved = nonce, target, tuple(reserved)

    def pack(self):
        return struct.pack("<BBBBIIIIIQQQQQ", self.version, self.op, self.side, self.flags,
                           self.market, self.account, self.price, self.qty, self.pad,
                           self.nonce, self.target, *self.reserved)

    def __repr__(self):
        name = {OP_LIMIT: "limit", OP_CANCEL: "cancel"}.get(self.op, f"op{self.op}")
        side = {BID: "bid", ASK: "ask"}.get(self.side, f"side{self.side}")
        tail = f"qty={self.qty}" if self.op == OP_LIMIT else f"target={self.target}"
        return f"<{name} {side} p={self.price} {tail} acct={self.account}>"


def limit(side, price, qty, account=0, **more):
    return Tx(OP_LIMIT, side, price, qty, account, **more)


def cancel(side, price, target, account=0, **more):
    return Tx(OP_CANCEL, side, price, 0, account, target, **more)


class Outcome:
    __slots__ = ("position", "status", "reason", "fills", "filled", "rested", "notional", "digest")

    def __init__(self, position):
        self.position, self.status, self.reason = position, ACCEPTED, OK
        self.fills = self.filled = self.rested = self.notional = 0
        self.digest = bytes(32)

    def head(self):
        return struct.pack("<QBBBBIIIQ", self.position, self.status, self.reason, 0, 0,
                           self.fills, self.filled, self.rested, self.notional)

    def pack(self):
        return self.head() + self.digest

    def key(self):
        return (self.position, self.status, self.reason, self.fills, self.filled, self.rested, self.notional)


def pack_fill(fill):
    position, account, price, qty = fill
    return struct.pack("<QIIII", position, account, price, qty, 0)


def validate(market, tx):
    if tx.version != 0:
        return BAD_VERSION
    if tx.flags != 0 or tx.pad != 0 or any(tx.reserved):
        return BAD_FORMAT
    if tx.market != market:
        return BAD_MARKET
    if tx.op not in (OP_LIMIT, OP_CANCEL):
        return UNKNOWN_OP
    if tx.account >= ACCOUNTS:
        return BAD_ACCOUNT
    if tx.side > ASK:
        return BAD_SIDE
    if tx.price >= TICKS:
        return BAD_PRICE
    if tx.op == OP_LIMIT and tx.qty == 0:
        return BAD_QTY
    return OK


class Book:
    """One market. Levels are lists of [position, account, remaining], oldest first."""

    def __init__(self, market=MARKET, executed=0, digest=None):
        self.market, self.executed = market, executed
        self.digest = digest if digest is not None else sha(STREAM_DOMAIN + struct.pack("<I", market))
        self.levels = {}
        self.balances = {}
        self.live = 0

    def clone(self):
        other = Book(self.market, self.executed, self.digest)
        other.levels = {key: [list(order) for order in line] for key, line in self.levels.items()}
        other.balances = {account: list(value) for account, value in self.balances.items()}
        other.live = self.live
        return other

    def best(self, side):
        prices = [price for (s, price), line in self.levels.items() if s == side and line]
        if not prices:
            return None
        return max(prices) if side == BID else min(prices)

    def rest(self, side, price, position, account, qty):
        self.levels.setdefault((side, price), []).append([position, account, qty])
        self.live += 1

    def add_balance(self, account, lots, cash):
        balance = self.balances.setdefault(account, [0, 0])
        balance[0] += lots
        balance[1] += cash

    def walk(self, tx):
        """The makers a limit order would trade with, in order: (price, order, take)."""
        opposite, remaining, out = tx.side ^ 1, tx.qty, []
        prices = sorted((price for (s, price), line in self.levels.items() if s == opposite and line),
                        reverse=opposite == BID)
        for price in prices:
            if not remaining or (price > tx.price if tx.side == BID else price < tx.price):
                break
            for order in self.levels[(opposite, price)]:
                if not remaining:
                    break
                take = min(remaining, order[2])
                out.append((price, order, take))
                remaining -= take
        return out, remaining

    def limit(self, tx, out, fills):
        walk, remaining = self.walk(tx)
        projected = {}
        for price, order, take in walk:
            if order[1] == tx.account:
                continue  # a self-trade moves nothing
            lots = take if tx.side == BID else -take
            cash = lots * price
            for account, d_lots, d_cash in ((tx.account, lots, -cash), (order[1], -lots, cash)):
                value = projected.get(account) or list(self.balances.get(account, (0, 0)))
                value[0] += d_lots
                value[1] += d_cash
                if not (I64_MIN <= value[0] <= I64_MAX and I64_MIN <= value[1] <= I64_MAX):
                    return ARITHMETIC_OVERFLOW
                projected[account] = value
        opposite = tx.side ^ 1
        for price, order, take in walk:
            fills.append((order[0], order[1], price, take))
            if order[1] != tx.account:
                lots = take if tx.side == BID else -take
                self.add_balance(tx.account, lots, -lots * price)
                self.add_balance(order[1], -lots, lots * price)
            order[2] -= take
            out.fills += 1
            out.filled += take
            out.notional += take * price
            if order[2] == 0:
                self.levels[(opposite, price)].remove(order)
                self.live -= 1
        if remaining == 0:
            return OK
        if self.live == ORDERS:
            out.reason = REMAINDER_DROPPED
            return OK
        self.rest(tx.side, tx.price, out.position, tx.account, remaining)
        out.rested = remaining
        return OK

    def cancel(self, tx, out):
        line = self.levels.get((tx.side, tx.price), [])
        for order in line:
            if order[0] == tx.target:
                if order[1] != tx.account:
                    return NOT_OWNER
                out.rested = order[2]
                line.remove(order)
                self.live -= 1
                return OK
        return NOT_FOUND

    def seal(self, tx, out, fills):
        out.digest = sha(self.digest + tx.pack() + b"".join(pack_fill(f) for f in fills) + out.head())
        self.digest = out.digest

    def apply(self, tx, position):
        """One event, the way tc::apply_event does it."""
        self.executed = position
        out, fills = Outcome(position), []
        reason = validate(self.market, tx)
        if reason == OK:
            reason = self.limit(tx, out, fills) if tx.op == OP_LIMIT else self.cancel(tx, out)
        if reason != OK:
            out.status, out.reason = REJECTED, reason
        self.seal(tx, out, fills)
        return out, fills

    def root(self):
        data = bytearray(STATE_DOMAIN)
        data += struct.pack("<IQ", self.market, self.executed) + self.digest
        data += struct.pack("<IIII", TICKS, ORDERS, ACCOUNTS, self.live)
        flat = [0] * (2 * ACCOUNTS)
        for account, (lots, cash) in self.balances.items():
            flat[2 * account], flat[2 * account + 1] = lots, cash
        data += struct.pack(f"<{2 * ACCOUNTS}q", *flat)
        at = 0  # empty levels are a zero count each
        for (side, price), line in sorted(self.levels.items()):
            if not line:
                continue
            index = side * TICKS + price
            data += bytes(4 * (index - at)) + struct.pack("<I", len(line))
            for position, account, remaining in line:
                data += struct.pack("<QII", position, account, remaining)
            at = index + 1
        data += bytes(4 * (2 * TICKS - at))
        return sha(bytes(data))

    def canonical(self):
        return (self.executed, self.digest, self.live,
                {k: v for k, v in sorted((a, tuple(b)) for a, b in self.balances.items()) if v != (0, 0)},
                {k: [tuple(o) for o in line] for k, line in sorted(self.levels.items()) if line})


# ---- merged rules: lists of breakpoints ---------------------------------------
# A rule maps "where the seller ahead finished" to "where this seller finishes".
# It is a list of points (x, y), x rising from 0. Between two points it is flat
# when the y values are equal and rises one for one otherwise; past the last
# point it rises one for one.

def rule(arrive, stock, leave):
    if leave is None:
        return [(0, stock)] if arrive == 0 else [(0, arrive + stock), (arrive, arrive + stock)]
    turn = leave - stock
    if turn > arrive:
        points = [(0, arrive + stock)]
        if arrive > 0:
            points.append((arrive, arrive + stock))
        return points + [(turn, leave), (leave, leave)]
    return [(0, 0)] if leave == 0 else [(0, leave), (leave, leave)]


def evaluate(points, x):
    j = len(points) - 1
    while points[j][0] > x:
        j -= 1
    px, py = points[j]
    if j + 1 < len(points) and points[j + 1][1] == py:
        return py
    return py + (x - px)


def push(points, x, y):
    if len(points) >= 2:
        (ax, ay), (bx, by) = points[-2], points[-1]
        flat = ay == by == y
        rising = by - ay == bx - ax and y - by == x - bx and by != ay and y != by
        if flat or rising:
            points[-1] = (x, y)
            return
    points.append((x, y))


def merge(first, second):
    """The rule for 'first, then second'."""
    out = []
    for j, (x, y) in enumerate(first):
        last = j + 1 == len(first)
        flat = not last and first[j + 1][1] == y
        push(out, x, evaluate(second, y))
        if flat:
            continue
        top = None if last else first[j + 1][1]
        for u, v in second:
            if u > y and (top is None or u < top):
                push(out, x + (u - y), v)
    return out


def resolve_tree(sellers, stats=None):
    """Starts by merging rules in pairs over 32 lanes, then handing values down."""
    count = len(sellers)
    chunk = max(1, -(-count // LANES))
    leaves = []
    for lane in range(LANES):
        points = [(0, 0)]
        for s in sellers[lane * chunk:(lane + 1) * chunk]:
            if s.leave is None and s.arrive == 0:
                points = [(x, y + s.stock) for x, y in points]
            else:
                points = merge(points, rule(s.arrive, s.stock, s.leave))
        leaves.append(points)
    levels = [leaves]
    while len(levels[-1]) > 2:
        below = levels[-1]
        levels.append([merge(below[2 * i], below[2 * i + 1]) for i in range(len(below) // 2)])
    if stats is not None:
        stats["points"] = max(stats.get("points", 0), max(len(p) for level in levels for p in level))
    values = [0, evaluate(levels[-1][0], 0)]
    for depth in range(len(levels) - 2, -1, -1):
        nodes, wider = levels[depth], []
        for i in range(len(nodes)):
            wider.append(values[i // 2] if i % 2 == 0 else evaluate(nodes[i - 1], values[i // 2]))
        values = wider
    for lane in range(LANES):
        x = values[lane]
        for s in sellers[lane * chunk:(lane + 1) * chunk]:
            s.start = max(x, s.arrive)
            s.end = s.start + s.stock if s.leave is None else max(s.start, min(s.start + s.stock, s.leave))
            x = s.end


def resolve_carry(sellers):
    x = 0
    for s in sellers:
        s.start = max(x, s.arrive)
        s.end = s.start + s.stock if s.leave is None else max(s.start, min(s.start + s.stock, s.leave))
        x = s.end


# ---- the range rule over a window ----------------------------------------------

REJECT, TAKER, JOIN, MAKER_CANCEL, TAKER_CANCEL = range(5)


class Seller:
    __slots__ = ("position", "account", "stock", "arrive", "leave", "cancel_event", "order", "join_event",
                 "start", "end", "take", "self_lots", "cancelled")

    def __init__(self, position, account, stock, arrive=0, order=None, join_event=None):
        self.position, self.account, self.stock, self.arrive = position, account, stock, arrive
        self.leave = self.cancel_event = None
        self.order, self.join_event = order, join_event
        self.start = self.end = self.take = self.self_lots = 0
        self.cancelled = False


def crosses_book(book, tx):
    best = book.best(tx.side ^ 1)
    return best is not None and (tx.price >= best if tx.side == BID else tx.price <= best)


def next_run(book, events, reasons, begin, mode):
    """(end, taker side) of the run that starts at `begin`."""
    count = len(events)
    is_limit = lambda i: reasons[i] == OK and events[i].op == OP_LIMIT
    if mode == "cut":
        if not is_limit(begin):
            return begin + 1, BID
        end = begin + 1
        while end < count and is_limit(end) and events[end].side == events[begin].side:
            end += 1
        return end, events[begin].side
    takers = None
    for i in range(begin, count):
        if is_limit(i) and crosses_book(book, events[i]):
            takers = events[i].side
            break
    if takers is None:
        takers = next((events[i].side for i in range(begin, count) if is_limit(i)), BID)
    end = begin
    while end < count:
        if is_limit(end) and events[end].side != takers and crosses_book(book, events[end]):
            break
        end += 1
    return end, takers


def scan_run(book, events, positions, reasons, begin, end, takers, resolve, stats):
    """Match events[begin:end] in place with the range rule. Returns the end actually used."""
    makers = takers ^ 1
    rank = (lambda price: price) if takers == BID else (lambda price: TICKS - 1 - price)
    while True:
        count = end - begin
        run = events[begin:end]
        kind = []
        for i, tx in enumerate(run):
            if reasons[begin + i] != OK:
                kind.append(REJECT)
            elif tx.op == OP_LIMIT:
                kind.append(TAKER if tx.side == takers else JOIN)
            else:
                kind.append(TAKER_CANCEL if tx.side == takers else MAKER_CANCEL)
        want = [tx.qty if kind[i] == TAKER else 0 for i, tx in enumerate(run)]
        fills = [[] for _ in run]
        outs = [Outcome(positions[begin + i]) for i in range(count)]
        moved = [[0, 0] for _ in run]
        done = [False] * count
        levels = []
        candidates = {price for (side, price), line in book.levels.items() if side == makers and line}
        candidates |= {tx.price for i, tx in enumerate(run) if kind[i] == JOIN}
        handled = set()
        while True:
            reach = [rank(run[i].price) for i in range(count) if kind[i] == TAKER and want[i]]
            if not reach:
                break
            open_levels = [p for p in candidates if p not in handled and rank(p) <= max(reach)]
            if not open_levels:
                break
            price = min(open_levels, key=rank)
            handled.add(price)
            demand = [want[i] if kind[i] == TAKER and rank(price) <= rank(run[i].price) else 0 for i in range(count)]
            before, total = [], 0
            for d in demand:
                before.append(total)
                total += d
            sellers = [Seller(o[0], o[1], o[2], order=o) for o in book.levels.get((makers, price), [])]
            target = {}
            for i, tx in enumerate(run):
                if tx.price != price:
                    continue
                if kind[i] == JOIN:
                    sellers.append(Seller(positions[begin + i], tx.account, tx.qty, before[i], join_event=i))
                    done[i] = True
                    outs[i].rested = tx.qty
                elif kind[i] == MAKER_CANCEL:
                    done[i] = True
                    for s in sellers:
                        if s.position == tx.target:
                            target[i] = s
                            if s.account == tx.account and s.cancel_event is None:
                                s.cancel_event, s.leave = i, before[i]
            (resolve_tree(sellers, stats) if resolve == "tree" else resolve_carry(sellers))
            for s in sellers:
                s.take = min(s.end, total) - min(s.start, total)
            for i in range(count):
                if not demand[i]:
                    continue
                low, high = before[i], before[i] + demand[i]
                for s in sellers:
                    qty = min(high, s.end) - max(low, s.start)
                    if qty > 0:
                        fills[i].append((s.position, s.account, price, qty))
                        outs[i].fills += 1
                        outs[i].filled += qty
                        outs[i].notional += qty * price
                        want[i] -= qty
                        if s.account == run[i].account:
                            s.self_lots += qty
                        else:
                            lots = qty if takers == BID else -qty
                            moved[i][0] += lots
                            moved[i][1] -= lots * price
            for i, tx in enumerate(run):
                if kind[i] != MAKER_CANCEL or tx.price != price:
                    continue
                s = target.get(i)
                if s is None:
                    outs[i].status, outs[i].reason = REJECTED, NOT_FOUND
                    continue
                sold = max(0, min(s.start + s.stock, before[i]) - s.start)
                gone = (s.cancel_event is not None and s.cancel_event < i) or sold >= s.stock
                if gone:
                    outs[i].status, outs[i].reason = REJECTED, NOT_FOUND
                elif s.account != tx.account:
                    outs[i].status, outs[i].reason = REJECTED, NOT_OWNER
                else:
                    outs[i].rested = s.stock - sold
                    s.cancelled = True
            levels.append((price, sellers))
        # A joined order was treated as a pure maker. That holds only if no taker
        # before it is left resting at a price it would trade with.
        broken = None
        for j in range(count):
            if kind[j] == JOIN and any(kind[i] == TAKER and want[i] and rank(run[i].price) >= rank(run[j].price)
                                       for i in range(j)):
                broken = j
                break
        if broken is None:
            break
        end = begin + broken
        if stats is not None:
            stats["cut_short"] = stats.get("cut_short", 0) + 1
    for price, sellers in levels:
        for s in sellers:
            lots = s.take - s.self_lots
            if lots:
                signed = -lots if takers == BID else lots
                book.add_balance(s.account, signed, -signed * price)
            left = s.stock - s.take
            if s.order is not None:
                if s.cancelled or left == 0:
                    book.levels[(makers, price)].remove(s.order)
                    book.live -= 1
                else:
                    s.order[2] = left
            elif not s.cancelled and left:
                book.rest(makers, price, s.position, s.account, left)
    for i, tx in enumerate(run):
        out = outs[i]
        if kind[i] == REJECT:
            out.status, out.reason = REJECTED, reasons[begin + i]
        elif kind[i] == TAKER:
            if moved[i] != [0, 0]:
                book.add_balance(tx.account, *moved[i])
            if want[i]:
                book.rest(takers, tx.price, out.position, tx.account, want[i])
                out.rested = want[i]
        elif kind[i] == JOIN:
            if not done[i]:
                book.rest(makers, tx.price, out.position, tx.account, tx.qty)
                out.rested = tx.qty
        elif not done[i]:
            reason = book.cancel(tx, out)
            if reason != OK:
                out.status, out.reason = REJECTED, reason
        yield out, fills[i]


def window_range(book, events, positions, mode="merged", resolve="carry", stats=None):
    """Match a window in place. mode: merged (through cancels), cut (stop at each), serial."""
    stats = stats if stats is not None else {}
    count = len(events)
    reasons = [validate(book.market, tx) for tx in events]
    demand = sum(tx.qty for tx, reason in zip(events, reasons) if reason == OK and tx.op == OP_LIMIT)
    cash = demand * (TICKS - 1)
    safe = all(I64_MIN + demand <= lots <= I64_MAX - demand and I64_MIN + cash <= money <= I64_MAX - cash
               for lots, money in book.balances.values())
    results = []
    if mode == "serial" or not safe:
        stats["serial_windows"] = stats.get("serial_windows", 0) + 1
        for tx, position in zip(events, positions):
            results.append(book.apply(tx, position))
        return results
    begin = 0
    while begin < count:
        end, takers = next_run(book, events, reasons, begin, mode)
        limits = sum(1 for i in range(begin, end) if reasons[i] == OK and events[i].op == OP_LIMIT)
        if end - begin < 2 or limits > ORDERS - book.live:
            stats["serial_events"] = stats.get("serial_events", 0) + end - begin
            for i in range(begin, end):
                results.append(book.apply(events[i], positions[i]))
            begin = end
            continue
        stats["scan_runs"] = stats.get("scan_runs", 0) + 1
        for out, fills in scan_run(book, events, positions, reasons, begin, end, takers, resolve, stats):
            tx = events[len(results)]
            book.executed = out.position
            book.seal(tx, out, fills)
            results.append((out, fills))
        begin = len(results)
    return results


# ---- windows -------------------------------------------------------------------

class Window:
    """A starting book plus up to 32 events. `orders` are (side, price, position, account, remaining)."""

    def __init__(self, name, orders, events, executed=None, balances=None, digest=None, positions=None):
        self.name, self.orders, self.events = name, orders, events
        top = max((o[2] for o in orders), default=0)
        self.executed = top if executed is None else executed
        self.balances = balances or {}
        self.digest = digest if digest is not None else sha(b"cancel-scan window " + name.encode())
        self.positions = positions or [self.executed + 1 + i for i in range(len(events))]
        assert len(events) <= LANES and len(self.positions) == len(events)

    def book(self):
        book = Book(MARKET, self.executed, self.digest)
        for side, price, position, account, remaining in self.orders:
            book.rest(side, price, position, account, remaining)
        for account, (lots, cash) in self.balances.items():
            book.balances[account] = [lots, cash]
        return book

    def mirrored(self):
        flip = lambda price: TICKS - 1 - price if price < TICKS else price
        events = []
        for tx in self.events:
            other = Tx(tx.op, tx.side ^ 1 if tx.side <= ASK else tx.side, flip(tx.price), tx.qty, tx.account,
                       tx.target, tx.nonce, tx.market, tx.version, tx.flags, tx.pad, tx.reserved)
            events.append(other)
        orders = [(side ^ 1, flip(price), position, account, remaining)
                  for side, price, position, account, remaining in self.orders]
        balances = {account: (-lots, cash) for account, (lots, cash) in self.balances.items()}
        return Window(self.name + "/mirror", orders, events, self.executed, balances, self.digest, self.positions)


def line(side, price, stocks, first, accounts):
    """A level of resting orders with consecutive positions."""
    return [(side, price, first + i, accounts[i % len(accounts)], stock) for i, stock in enumerate(stocks)]


def number(events):
    for i, tx in enumerate(events):
        tx.nonce = i
    return events


def hand_made():
    """Edge cases with the expected result written down before any code ran them."""
    cases = []
    two = line(ASK, 100, [10, 10], 1, [1, 2])

    def case(name, orders, events, expect=None, **more):
        window = Window(name, orders, number(events), **more)
        window.expect = expect or {}
        cases.append(window)

    # The design note's example: buy 5, the front seller leaves, buy 5.
    case("front seller leaves half sold", two,
         [limit(BID, 100, 5, 3), cancel(ASK, 100, 1, 1), limit(BID, 100, 5, 3)],
         {0: ("fills", [(1, 1, 100, 5)]), 1: ("rested", 5), 2: ("fills", [(2, 2, 100, 5)])})
    case("seller leaves before the front reaches it", two,
         [limit(BID, 100, 3, 3), cancel(ASK, 100, 2, 2), limit(BID, 100, 10, 3)],
         {1: ("rested", 10), 2: ("fills", [(1, 1, 100, 7)])})
    case("cancel after the seller sold out is not found", two,
         [limit(BID, 100, 10, 3), cancel(ASK, 100, 1, 1), limit(BID, 100, 4, 3)],
         {1: ("reason", NOT_FOUND), 2: ("fills", [(2, 2, 100, 4)])})
    case("cancel exactly when the front arrives", two,
         [limit(BID, 100, 10, 3), cancel(ASK, 100, 2, 2), limit(BID, 100, 4, 3)],
         {1: ("rested", 10), 2: ("rested", 4)})
    case("second cancel and a stranger's cancel", two,
         [cancel(ASK, 100, 1, 2), limit(BID, 100, 4, 3), cancel(ASK, 100, 1, 1), cancel(ASK, 100, 1, 1),
          cancel(ASK, 100, 1, 2), limit(BID, 100, 4, 3)],
         {0: ("reason", NOT_OWNER), 2: ("rested", 6), 3: ("reason", NOT_FOUND), 4: ("reason", NOT_FOUND),
          5: ("fills", [(2, 2, 100, 4)])})
    case("a stranger's cancel after the seller sold out", two,
         [limit(BID, 100, 10, 3), cancel(ASK, 100, 1, 2)], {1: ("reason", NOT_FOUND)})
    case("cancel names a position that is not on that level", two,
         [cancel(ASK, 100, 77, 1), cancel(ASK, 101, 1, 1), cancel(BID, 100, 1, 1), limit(BID, 100, 1, 3)],
         {0: ("reason", NOT_FOUND), 1: ("reason", NOT_FOUND), 2: ("reason", NOT_FOUND)})
    ladder = line(ASK, 100, [4, 4], 1, [1, 2]) + line(ASK, 101, [5], 3, [1]) + line(ASK, 103, [6, 6], 4, [2, 1])
    case("limits reach only part of the line", ladder,
         [limit(BID, 100, 6, 3), limit(BID, 102, 9, 4), cancel(ASK, 103, 4, 2), limit(BID, 103, 9, 3),
          limit(BID, 99, 5, 4), limit(BID, 1023, 3, 3)],
         {0: ("fills", [(1, 1, 100, 4), (2, 2, 100, 2)]), 1: ("fills", [(2, 2, 100, 2), (3, 1, 101, 5)]),
          2: ("rested", 6), 3: ("fills", [(5, 1, 103, 6)]), 4: ("rested", 5), 5: ("rested", 3)})
    case("cancel on a far level while a near one trades", ladder,
         [limit(BID, 100, 3, 3), cancel(ASK, 103, 5, 1), limit(BID, 103, 30, 4)],
         {2: ("fills", [(1, 1, 100, 1), (2, 2, 100, 4), (3, 1, 101, 5), (4, 2, 103, 6)])})
    bids = line(BID, 95, [5, 5], 1, [5, 6])
    asks = line(ASK, 100, [4], 3, [1])
    # Events in the windows below take positions 4, 5, 6, ... (5, 6, 7 in the first).
    case("a seller joins an empty line after buying passed", bids + asks + line(ASK, 101, [10], 4, [2]),
         [limit(BID, 101, 6, 3), limit(ASK, 100, 5, 2), limit(BID, 100, 3, 4)],
         {0: ("fills", [(3, 1, 100, 4), (4, 2, 101, 2)]), 1: ("rested", 5), 2: ("fills", [(6, 2, 100, 3)])})
    case("a seller joins behind a line and is reached", bids + asks,
         [limit(ASK, 100, 5, 2), limit(BID, 100, 6, 3), cancel(ASK, 100, 4, 2), limit(BID, 101, 4, 4)],
         {1: ("fills", [(3, 1, 100, 4), (4, 2, 100, 2)]), 2: ("rested", 3), 3: ("rested", 4)})
    case("a seller joins at a better price", bids + asks,
         [limit(ASK, 98, 2, 2), limit(BID, 100, 5, 3), limit(ASK, 97, 1, 2), limit(BID, 97, 3, 4)],
         {1: ("fills", [(4, 2, 98, 2), (3, 1, 100, 3)]), 3: ("fills", [(6, 2, 97, 1)])})
    case("a joined seller is cancelled before and after it sells", bids + asks,
         [limit(ASK, 99, 4, 2), cancel(ASK, 99, 4, 2), limit(ASK, 99, 4, 2), limit(BID, 99, 3, 3),
          cancel(ASK, 99, 6, 2), limit(BID, 99, 2, 3), cancel(ASK, 99, 6, 2)],
         {1: ("rested", 4), 3: ("fills", [(6, 2, 99, 3)]), 4: ("rested", 1), 5: ("rested", 2),
          6: ("reason", NOT_FOUND)})
    case("a seller that meets an earlier buyer's remainder trades on arrival", bids + asks,
         [limit(BID, 101, 7, 3), limit(ASK, 100, 5, 2), limit(BID, 100, 4, 4)],
         {0: ("rested", 3), 1: ("fills", [(4, 3, 101, 3)]), 2: ("fills", [(5, 2, 100, 2)])})
    case("a seller through the resting bids changes the taker side", bids + asks,
         [limit(BID, 100, 2, 3), limit(ASK, 95, 7, 2), limit(BID, 100, 5, 4), cancel(BID, 95, 2, 6)],
         {1: ("fills", [(1, 5, 95, 5), (2, 6, 95, 2)]), 2: ("fills", [(3, 1, 100, 2)]), 3: ("rested", 3)})
    case("takers' own side: cancel an old bid and a fresh remainder", bids + asks,
         [limit(BID, 100, 6, 3), cancel(BID, 100, 4, 3), cancel(BID, 95, 1, 5), cancel(BID, 100, 4, 3),
          limit(BID, 96, 2, 4), cancel(BID, 96, 8, 3), cancel(BID, 96, 8, 4)],
         {1: ("rested", 2), 2: ("rested", 5), 3: ("reason", NOT_FOUND), 5: ("reason", NOT_OWNER), 6: ("rested", 2)})
    case("self-trade uses the line and moves no balance", two,
         [limit(BID, 100, 12, 1), cancel(ASK, 100, 2, 2), limit(BID, 100, 3, 2)],
         {0: ("fills", [(1, 1, 100, 10), (2, 2, 100, 2)]), 1: ("rested", 8), 2: ("rested", 3)})
    bad = [limit(BID, 100, 2, 3) for _ in range(10)]
    bad[1].version = 2
    bad[2].flags = 1
    bad[3].market = 9
    bad[4].op = 99
    bad[5].account = ACCOUNTS
    bad[6].side = 3
    bad[7].price = TICKS
    bad[8].qty = 0
    bad[9].reserved = (0, 0, 1)
    case("malformed events sit in the window", two, bad + [cancel(ASK, 100, 1, 1), limit(BID, 100, 2, 3)],
         {i: ("reason", i) for i in range(1, 9)} | {9: ("reason", BAD_FORMAT), 10: ("rested", 8),
                                                     11: ("fills", [(2, 2, 100, 2)])})
    case("a balance that could overflow sends the window one at a time", two,
         [limit(BID, 100, 5, 3), cancel(ASK, 100, 1, 1), limit(BID, 100, 5, 4)],
         {0: ("reason", ARITHMETIC_OVERFLOW), 2: ("fills", [(2, 2, 100, 5)])},
         balances={3: (I64_MAX - 2, 0)})
    case("positions with gaps above 32 bits", [(ASK, 100, (1 << 40) + 1, 1, 10), (ASK, 100, (1 << 40) + 5, 2, 10)],
         [limit(BID, 100, 5, 3), cancel(ASK, 100, (1 << 40) + 1, 1), limit(BID, 100, 5, 3)],
         {2: ("fills", [((1 << 40) + 5, 2, 100, 5)])},
         executed=(1 << 40) + 9, positions=[(1 << 40) + 10, (1 << 40) + 20, (1 << 41) + 3])
    deep = line(ASK, 100, [1] * 200, 1, [1, 2, 5])
    case("one buyer takes more sellers than a private row holds", deep,
         [limit(BID, 100, 150, 3), cancel(ASK, 100, 180, 5), limit(BID, 100, 60, 4)],
         {0: ("filled", 150), 1: ("rested", 1), 2: ("filled", 49)})
    full = line(ASK, 900, [1] * (ORDERS - 1), 1, [1])
    case("no free slot for every remainder: one at a time, the last is dropped", full,
         [limit(BID, 100, 2, 3), limit(BID, 101, 2, 3), cancel(ASK, 900, 7, 1), limit(BID, 102, 2, 4)],
         {0: ("rested", 2), 1: ("reason", REMAINDER_DROPPED), 2: ("rested", 1), 3: ("rested", 2)})
    most = (1 << 32) - 1
    case("the largest quantities", line(ASK, 100, [most, most], 1, [1, 2]),
         [limit(BID, 100, most, 3), limit(BID, 100, 5, 4), cancel(ASK, 100, 2, 2), limit(BID, 100, 7, 3),
          limit(ASK, 101, most, 1), limit(BID, 101, most, 4)],
         {0: ("filled", most), 1: ("fills", [(2, 2, 100, 5)]), 2: ("rested", most - 5), 3: ("rested", 7),
          5: ("notional", most * 101)})
    case("a single event", two, [cancel(ASK, 100, 1, 1)], {0: ("rested", 10)})
    case("an empty book", [], [limit(BID, 100, 5, 3), cancel(BID, 100, 1, 3), limit(ASK, 100, 2, 4),
                               cancel(ASK, 100, 3, 4)],
         {1: ("rested", 5), 2: ("rested", 2), 3: ("rested", 2)})
    cases += [w.mirrored() for w in cases if "malformed" not in w.name]
    return cases


def cancel_sweep(seed, sellers, cancels, events=32, share=0.5, price=500, accounts=8):
    """One ask level, `cancels` owner cancels spread through marketable buys."""
    rng = random.Random(f"sweep {seed} {sellers} {cancels} {events}")
    stocks = [rng.randint(1, 9) for _ in range(sellers)]
    orders = line(ASK, price, stocks, 1, list(range(1, accounts + 1)))
    rng.shuffle(orders)
    orders = [(side, p, i + 1, account, stock) for i, (side, p, _, account, stock) in enumerate(orders)]
    # Depth behind the touch, out of the buyers' reach, as a real book has: without it an
    # emptied level sends every matcher looking through hundreds of empty prices for the next one.
    orders.append((ASK, price + 1, sellers + 1, accounts + 1, 1000))
    buys = events - cancels
    each = max(1, round(sum(stocks) * share / max(1, buys)))
    slots = set(rng.sample(range(events), cancels))
    line_orders = orders[:sellers]
    victims = (rng.sample(line_orders, cancels) if cancels <= sellers
               else [rng.choice(line_orders) for _ in range(cancels)])
    out = []
    for i in range(events):
        if i in slots:
            victim = victims.pop()
            out.append(cancel(ASK, price, victim[2], victim[3]))
        else:
            out.append(limit(BID, price, max(1, each + rng.randint(-each // 2, each // 2)), 100 + rng.randrange(8)))
    return Window(f"sweep/{sellers}/{cancels}/{seed}", orders, number(out))


def maker_flow(seed, events=32, depth=6, takers="buy", top=500):
    """Machine market makers cancel and replace quotes at the top of a two-sided book."""
    rng = random.Random(f"flow {seed} {events} {depth} {takers}")
    orders, position = [], 1
    quotes = {BID: [], ASK: []}
    for level in range(4):
        for side, price in ((ASK, top + level), (BID, top - 2 - level)):
            for _ in range(depth):
                account = 1 + rng.randrange(6)
                order = (side, price, position, account, rng.randint(2, 12))
                position += 1
                quotes[side].append(order)
    orders = sorted(quotes[BID] + quotes[ASK], key=lambda o: o[2])
    live = {BID: list(quotes[BID]), ASK: list(quotes[ASK])}
    out = []
    while len(out) < events:
        roll = rng.random()
        here = position + len(out)
        if roll < 0.25:
            side = BID if takers == "buy" or (takers == "both" and rng.random() < 0.5) else ASK
            price = top + rng.choice((0, 0, 1)) if side == BID else top - 2 - rng.choice((0, 0, 1))
            out.append(limit(side, price, rng.randint(1, 10), 100 + rng.randrange(8)))
            continue
        side = rng.choice((BID, ASK))
        near = [o for o in live[side] if abs(o[1] - (top if side == ASK else top - 2)) <= 1]
        if not near or len(out) + 2 > events:
            out.append(limit(BID if takers != "sell" else ASK, top if takers != "sell" else top - 2,
                             rng.randint(1, 6), 100 + rng.randrange(8)))
            continue
        old = rng.choice(near)
        live[side].remove(old)
        out.append(cancel(side, old[1], old[2], old[3]))
        price = (top + rng.choice((0, 0, 1)) if side == ASK else top - 2 - rng.choice((0, 0, 1)))
        fresh = (side, price, here + 1, old[3], rng.randint(2, 12))
        live[side].append(fresh)
        out.append(limit(side, price, fresh[4], old[3]))
    return Window(f"flow/{takers}/{depth}/{seed}", orders, number(out[:events]))


def random_window(seed, events=None):
    """Anything goes near the spread: both sides, cancels of old and new orders, bad events."""
    rng = random.Random(f"random {seed}")
    events = events or rng.choice((1, 2, 3, 5, 8, 13, 21, 32, 32, 32))
    orders, position = [], 1
    spread = rng.choice((0, 1, 1, 2, 4))
    mid = rng.randrange(40, 980)
    for level in range(rng.randint(0, 4)):
        for _ in range(rng.randint(0, rng.choice((2, 5, 12)))):
            orders.append((ASK, mid + 1 + level * rng.choice((1, 1, 2)), position, rng.randrange(6), rng.randint(1, 9)))
            position += 1
    for level in range(rng.randint(0, 4)):
        for _ in range(rng.randint(0, rng.choice((2, 5, 12)))):
            orders.append((BID, mid - spread - level * rng.choice((1, 1, 2)), position, rng.randrange(6), rng.randint(1, 9)))
            position += 1
    orders.sort(key=lambda o: (o[0], o[1], o[2]))
    executed = position + rng.choice((0, 0, 5))
    positions, here = [], executed
    for _ in range(events):
        here += rng.choice((1, 1, 1, 1, 3))
        positions.append(here)
    bias = rng.choice((0.5, 0.9, 0.1))
    cancel_rate = rng.choice((0.1, 0.3, 0.6))
    out = []
    for i in range(events):
        roll = rng.random()
        side = BID if rng.random() < bias else ASK
        if roll < cancel_rate and (orders or i):
            if i and rng.random() < 0.35:
                j = rng.randrange(i)
                old = out[j]
                tx = cancel(old.side if old.side <= ASK else 0, min(old.price, TICKS - 1), positions[j], old.account)
            elif orders:
                o = rng.choice(orders)
                tx = cancel(o[0], o[1], o[2], o[3])
            else:
                tx = cancel(side, mid, rng.randrange(1, 9), rng.randrange(6))
            if rng.random() < 0.08:
                tx.account = rng.randrange(6)
            if rng.random() < 0.05:
                tx.target += rng.choice((-1, 1))
            if rng.random() < 0.04:
                tx.price = min(TICKS - 1, tx.price + 1)
        else:
            reach = rng.choice((-2, -1, 0, 0, 1, 1, 2, 3))
            price = mid + (reach if side == BID else 1 - spread - reach)
            tx = limit(side, max(0, min(TICKS - 1, price)), rng.choice((1, 2, 3, 5, 8, 20)), rng.randrange(8))
        if rng.random() < 0.03:
            field = rng.choice(("version", "flags", "market", "op", "account", "side", "price", "qty"))
            setattr(tx, field, {"version": 1, "flags": 4, "market": 8, "op": 7, "account": ACCOUNTS + 3, "side": 2,
                                "price": TICKS + 5, "qty": 0}[field])
        out.append(tx)
    balances = {}
    if rng.random() < 0.3:
        for account in range(8):
            balances[account] = (rng.randint(-1000, 1000), rng.randint(-100000, 100000))
    if rng.random() < 0.02:
        balances[rng.randrange(8)] = (rng.choice((I64_MAX - 3, I64_MIN + 3)), rng.choice((I64_MIN + 500, I64_MAX - 500)))
    return Window(f"random/{seed}", orders, number(out), executed=executed, balances=balances, positions=positions)


def truth(window):
    book = window.book()
    initial = book.root()
    results = [book.apply(tx, position) for tx, position in zip(window.events, window.positions)]
    return book, initial, results


def same(left, right):
    return [(o.key(), o.digest, f) for o, f in left] == [(o.key(), o.digest, f) for o, f in right]


def check_expectations(window, results):
    for index, (field, value) in getattr(window, "expect", {}).items():
        out, fills = results[index]
        got = fills if field == "fills" else getattr(out, field)
        assert got == value, f"{window.name}: event {index} {field} is {got}, expected {value}"


def selftest(count, seed):
    """The range rule against the one-at-a-time matcher. Returns counts for the record."""
    modes = (("merged", "carry"), ("merged", "tree"), ("cut", "carry"), ("serial", "carry"))
    stats = {"windows": 0, "events": 0, "fills": 0, "cancels": 0, "modes": {"/".join(m): {} for m in modes}}
    cases = hand_made()
    for window in cases:
        if hasattr(window, "expect"):
            check_expectations(window, truth(window)[2])

    def families(i):
        yield random_window(seed * 1000003 + i)
        if i % 4 == 0:
            yield cancel_sweep(seed + i, (3, 16, 40, 130)[i // 4 % 4], (0, 1, 2, 4, 8, 16)[i // 16 % 6],
                               share=(0.3, 0.6, 1.1)[i // 96 % 3])
        if i % 4 == 1:
            yield maker_flow(seed + i, depth=(2, 6)[i // 4 % 2], takers=("buy", "both", "sell")[i // 8 % 3])

    def stream():
        yield from cases
        for i in range(count):
            for window in families(i):
                yield window
                if i % 3 == 0:
                    yield window.mirrored()

    for window in stream():
        book, _, expected = truth(window)
        stats["windows"] += 1
        stats["events"] += len(window.events)
        stats["fills"] += sum(len(f) for _, f in expected)
        stats["cancels"] += sum(1 for tx in window.events if tx.op == OP_CANCEL)
        for mode, resolve in modes:
            other = window.book()
            got = window_range(other, window.events, window.positions, mode, resolve, stats["modes"][f"{mode}/{resolve}"])
            wrong = not same(expected, got) or other.canonical() != book.canonical()
            if not wrong and stats["windows"] % 16 == 0:
                wrong = other.root() != book.root()
            if wrong:
                for i, ((a, af), (b, bf)) in enumerate(zip(expected, got)):
                    if (a.key(), af) != (b.key(), bf):
                        print(f"event {i} {window.events[i]}: truth {a.key()} {af} / rule {b.key()} {bf}")
                raise SystemExit(f"FAIL: {window.name} differs in mode {mode}/{resolve}")
    return stats


# ---- vectors for the device ----------------------------------------------------

def pack(windows):
    """Pools the GPU fixture reads. Returns (blobs, summary); every expected value is the truth."""
    descs, orders, balances, events, positions, expected, fills = (bytearray() for _ in range(7))
    n_orders = n_balances = n_events = n_fills = 0
    for index, window in enumerate(windows):
        book, initial, results = truth(window)
        step = 2 * ((index * 37 + 11) % (ORDERS // 2)) + 1  # odd: spreads orders over the slots
        window_fills = sum(len(f) for _, f in results)
        descs += struct.pack("<IIIIIIIIQII", n_orders, len(window.orders), n_balances, len(window.balances),
                             n_events, len(window.events), n_fills, window_fills, window.executed, MARKET, step)
        descs += window.digest + initial + book.root()
        for side, price, position, account, remaining in window.orders:
            orders += struct.pack("<QIIII", position, account, remaining, side, price)
        for account, (lots, cash) in sorted(window.balances.items()):
            balances += struct.pack("<qqII", lots, cash, account, 0)
        for (out, event_fills), tx, position in zip(results, window.events, window.positions):
            events += tx.pack()
            positions += struct.pack("<Q", position)
            expected += out.pack()
            for fill in event_fills:
                fills += pack_fill(fill)
        n_orders += len(window.orders)
        n_balances += len(window.balances)
        n_events += len(window.events)
        n_fills += window_fills
    blobs = {"descs": bytes(descs), "orders": bytes(orders), "balances": bytes(balances), "events": bytes(events),
             "positions": bytes(positions), "expected": bytes(expected), "fills": bytes(fills)}
    digest = hashlib.sha256()
    for name in sorted(blobs):
        digest.update(name.encode() + struct.pack("<Q", len(blobs[name])) + blobs[name])
    return blobs, {"windows": len(windows), "orders": n_orders, "events": n_events, "fills": n_fills,
                   "sha256": digest.hexdigest()}


DESC_BYTES = 48 + 96


def correctness_windows(random_count, seed=20261110):
    out = hand_made()
    for i in range(random_count):
        out.append(random_window(seed * 1000003 + i))
        if i % 3 == 0:
            out.append(out[-1].mirrored())
        if i % 8 == 0:
            out.append(cancel_sweep(seed + i, (3, 16, 40, 130)[i // 8 % 4], (0, 1, 2, 4, 8, 16)[i // 32 % 6],
                                    share=(0.3, 0.6, 1.1)[i // 192 % 3]))
        if i % 8 == 4:
            out.append(maker_flow(seed + i, depth=(2, 6)[i // 8 % 2], takers=("buy", "both", "sell")[i // 16 % 3]))
        if i % 24 == 7:
            out.append(out[-1].mirrored())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", type=int, metavar="N", help="random windows per family to compare")
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if args.selftest is None:
        parser.print_help()
        return
    stats = selftest(args.selftest, args.seed)
    print(stats)
    print(f"range rule equals one-at-a-time matching on {stats['windows']} windows "
          f"({stats['events']} events, {stats['fills']} fills) in every mode")


if __name__ == "__main__":
    sys.exit(main())
