#!/usr/bin/env python3
"""CPU reference for the settlement kernel's fixture (tests/settle.cu), and its cases.

The rulebook is model/src/settle.rs; the expected bytes of a card run come from
it, through the vector bin model/examples/settle_cases.rs. This module is the
independent second implementation the runner holds the bin to on every case
(tests/settle_gpu.py --no-gpu), the source of the broken-build predictions
(each mutation is an emulation flag below), and the case generators.

What it computes, per case, in the device's output order:
  outcomes (64 bytes each), the account table's 64 leaves, the accounts tree,
  root ok (u8), the phase's root, then the after state's canonical bytes.

Beyond the rulebook (each one this model's own choice):
the import row's field rules, the chain's stream digest over an import row,
rows other than imports once a market is closed, and closed_root (specified in
tensor/release/docs/markets.md, "Settlement"; not modelled in settle.rs).
"""
import hashlib
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import commitment_v2_model as F2  # noqa: E402
from settlement_vectors import parse as parse_vectors  # noqa: E402

TICKS, ORDERS, ACCOUNTS, GROUP = 1024, 4096, 1024, 16
M64 = (1 << 64) - 1
I64MIN, I64MAX = -(1 << 63), (1 << 63) - 1
OP_LIMIT, OP_CANCEL, OP_CLOSE, OP_SETTLE = 1, 2, 3, 4
OK, BAD_VERSION, BAD_FORMAT, BAD_MARKET, UNKNOWN_OP = 0, 1, 2, 3, 4
BAD_ACCOUNT, BAD_SIDE, BAD_PRICE, BAD_QTY, MARKET_CLOSED = 5, 6, 7, 8, 14
OPEN, CLOSED, FINAL = 0, 1, 2
VECTORS = HERE.parent / "model/vectors/settlement-v1.txt"
MAGIC = 0x314C5453
TX = struct.Struct("<BBBBIIIIIQQQQQ")
FIELDS = ("version", "op", "side", "flags", "market", "account", "price", "qty", "pad", "nonce", "target",
          "r0", "r1", "r2")

# The broken builds of tests/settle_mutations.py, as changes to this reference.
MUTATIONS = {
    "floor replaced by round": "round",
    "cap not applied": "nocap",
    "value at lo_value treated as positive": "lo_positive",
    "s computed in 64 bits": "s64",
    "book not emptied": "keep_book",
    "one account skipped (last row)": "skip_last",
    "cash scaled without k": "cash_no_k",
    "settled row written under the old leaf domain": "old_domain",
    "second settle accepted": "second_settle",
}


def sha(data):
    return hashlib.sha256(data).digest()


def tx(op, market, side=0, target=0, r0=0, **over):
    f = dict(version=0, op=op, side=side, flags=0, market=market, account=0, price=0, qty=0, pad=0, nonce=0,
             target=target, r0=r0, r1=0, r2=0)
    f.update(over)
    return TX.pack(*(f[k] for k in FIELDS))


def decode_tx(raw):
    return dict(zip(FIELDS, TX.unpack(raw)))


class Case:
    """mode 0: events (64-byte rows); mode 1: one settle pass (n, source, value)."""

    def __init__(self, name, market, executed, digest, terms, rows, orders, events=(), passing=None):
        self.name, self.market, self.executed, self.digest = name, market, executed, digest
        self.terms = terms                    # (lo_value, value_per_tick, k)
        self.rows = dict(rows)                # {account: (net_lots, cash_ticks)}, non-zero only
        self.orders = list(orders)            # [(side, price, position, account, remaining)] in book order
        self.events = list(events)
        self.passing = passing                # (n, source, value) for mode 1
        self.mode = 1 if passing is not None else 0

    def device(self):
        lo, vpt, k = self.terms
        n, source, value = self.passing or (0, 0, 0)
        head = struct.pack("<IIIIIIQ", MAGIC, self.mode, self.market, len(self.rows), len(self.orders),
                           len(self.events), self.executed) + self.digest
        head += struct.pack("<QQQQQI", lo, vpt, k, n, value, source)
        head = head.ljust(128, b"\0")
        body = b"".join(struct.pack("<IIqq", a, 0, *self.rows[a]) for a in sorted(self.rows))
        body += b"".join(struct.pack("<IIQII", *o) for o in self.orders)
        return head + body + b"".join(self.events)

    def text(self):
        lo, vpt, k = self.terms
        out = [f"case {self.name}", f"market {self.market} executed {self.executed} digest {self.digest.hex()}",
               f"terms {lo} {vpt} {k}"]
        out += [f"row {a} {self.rows[a][0]} {self.rows[a][1]}" for a in sorted(self.rows)]
        out += ["order " + " ".join(map(str, o)) for o in self.orders]
        out += [f"tx {e.hex()}" for e in self.events]
        if self.passing is not None:
            out.append("pass {} {} {}".format(*self.passing))
        out.append("end")
        return "\n".join(out) + "\n"


# ---- The reference ---------------------------------------------------------------------------

def per_lot(terms, value, mut=frozenset()):
    lo, vpt, k = terms
    if value <= lo:
        return 0
    x = (value - lo) * k
    cap = (TICKS - 1) * k
    if "s64" in mut:
        x &= M64
    q = (x + vpt // 2) // vpt if "round" in mut else x // vpt
    if "nocap" in mut:
        return q & M64
    return min(q, cap)


def row_bytes(net, cash):
    return struct.pack("<qq", net, cash)


def i128(v):
    return (v & ((1 << 128) - 1)).to_bytes(16, "little")


class State:
    def __init__(self, case):
        self.market, self.executed, self.digest = case.market, case.executed, case.digest
        self.terms = case.terms
        self.rows = [row_bytes(*case.rows.get(a, (0, 0))) for a in range(ACCOUNTS)]
        self.book = {}
        for side, price, position, account, remaining in case.orders:
            self.book.setdefault((side, price), []).append((position, account, remaining))
        self.phase, self.n, self.source, self.value, self.k, self.s = OPEN, 0, 0, 0, 0, 0

    def orders(self):
        for (side, price) in sorted(self.book):
            for o in self.book[(side, price)]:
                yield side, price, o

    def empty_book(self, mut):
        orders = [o for _, _, o in self.orders()]
        if "keep_book" not in mut:
            self.book = {}
        return len(orders), sum(o[2] for o in orders)

    def settle(self, n, source, value, mut):
        s = per_lot(self.terms, value, mut)
        k = self.terms[2]
        for a in range(ACCOUNTS):
            if "skip_last" in mut and a == ACCOUNTS - 1:
                continue
            net, cash = struct.unpack("<qq", self.rows[a])
            self.rows[a] = i128(cash * (1 if "cash_no_k" in mut else k) + net * s)
        self.phase, self.n, self.source, self.value, self.k, self.s = FINAL, n, source, value, k, s

    def valid_book(self):
        for (side, price), level in self.book.items():
            last = 0
            for position, account, remaining in level:
                if position <= last or position > self.executed or account >= ACCOUNTS or not remaining:
                    return False
                last = position
        return True


def chain_validate(st, f):
    """tc.cuh validate."""
    if f["version"]:
        return BAD_VERSION
    if f["flags"] or f["pad"] or f["r0"] or f["r1"] or f["r2"]:
        return BAD_FORMAT
    if f["market"] != st.market:
        return BAD_MARKET
    if f["op"] not in (OP_LIMIT, OP_CANCEL):
        return UNKNOWN_OP
    if f["account"] >= ACCOUNTS:
        return BAD_ACCOUNT
    if f["side"] > 1:
        return BAD_SIDE
    if f["price"] >= TICKS:
        return BAD_PRICE
    if f["op"] == OP_LIMIT and f["qty"] == 0:
        return BAD_QTY
    return OK


def import_reason(st, f, mut):
    close = f["op"] == OP_CLOSE
    if f["version"]:
        return BAD_VERSION
    if any(f[x] for x in ("flags", "account", "price", "qty", "pad", "nonce", "r1", "r2")) or \
            (close and (f["side"] or f["r0"])):
        return BAD_FORMAT
    if f["market"] != st.market:
        return BAD_MARKET
    if not close and f["side"] > 1:
        return BAD_SIDE
    if close and st.phase != OPEN:
        return MARKET_CLOSED
    if not close and st.phase == FINAL and "second_settle" not in mut:
        return MARKET_CLOSED
    return OK


def event(st, raw, mut):
    f = decode_tx(raw)
    rested = notional = 0
    if f["op"] in (OP_CLOSE, OP_SETTLE):
        reason = import_reason(st, f, mut)
        if reason == OK:
            rested, notional = st.empty_book(mut)
            if f["op"] == OP_CLOSE:
                st.phase, st.n = CLOSED, f["target"]
            else:
                st.settle(f["target"], f["side"], f["r0"], mut)
    elif st.phase == OPEN:
        reason = chain_validate(st, f)
        if reason == OK:
            raise ValueError("an order row on an open market is not modelled here")
    else:
        reason = chain_validate(st, f) or MARKET_CLOSED
    st.executed += 1
    head = struct.pack("<QBBHIIIQ", st.executed, 0 if reason == OK else 1, reason, 0, 0, 0, rested, notional)
    st.digest = sha(st.digest + raw + head)
    return head + st.digest


def encode_state(st):
    out = struct.pack("<IQ", st.market, st.executed) + st.digest
    out += struct.pack("<BQBQQQ", st.phase, st.n, st.source, st.value, st.k, st.s)
    orders = list(st.orders())
    out += struct.pack("<II", len(orders), len(orders))
    for side, price, (position, account, remaining) in orders:
        out += struct.pack("<BHQII", side, price, position, account, remaining)
    out += b"".join(st.rows)
    return out + bytes([st.valid_book()])


def rows_leaf(domain, g, rows):
    return sha(F2.domain(domain) + struct.pack("<I", g) + b"".join(rows[g * GROUP:(g + 1) * GROUP]))


def roots(st, mut):
    """(leaves, accounts root, ok, root) of the market in its phase."""
    final = st.phase == FINAL
    name = "amoeba/tensor/settled-leaf/v1" if final and "old_domain" not in mut else "amoeba/tensor/accounts-leaf/v2"
    leaves = [rows_leaf(name, g, st.rows) for g in range(ACCOUNTS // GROUP)]
    tree = F2.tree_hash(leaves)
    if final:
        data = F2.domain("amoeba/tensor/market-settled/v1") + struct.pack("<IQ", st.market, st.executed) + st.digest
        data += struct.pack("<IIII", TICKS, ORDERS, ACCOUNTS, GROUP)
        data += struct.pack("<QBQQQ", st.n, st.source, st.value, st.k, st.s) + tree
        return leaves, tree, True, sha(data)
    if not st.valid_book():
        return leaves, tree, False, bytes(32)
    balances = {a: struct.unpack("<qq", st.rows[a]) for a in range(ACCOUNTS)}
    root = F2.market_root(st.market, st.executed, st.digest, balances, st.book)
    if st.phase == CLOSED:
        root = sha(F2.domain("amoeba/tensor/market-closed/v1") + root + struct.pack("<Q", st.n))
    return leaves, tree, True, root


def run(case, mut=frozenset()):
    """The device's output bytes for a case."""
    st = State(case)
    out = b""
    if case.mode == 1:
        n, source, value = case.passing
        st.empty_book(mut)
        st.settle(n, source, value, mut)
    else:
        for raw in case.events:
            out += event(st, raw, mut)
    leaves, tree, ok, root = roots(st, mut)
    return out + b"".join(leaves) + tree + bytes([ok]) + root + encode_state(st)


def split(case, raw):
    """Name the parts of an output: outcomes, leaves, accounts_root, ok, root, state."""
    e = 64 * (len(case.events) if case.mode == 0 else 0)
    parts = {f"outcome {i}": raw[64 * i:64 * i + 64] for i in range(e // 64)}
    parts["leaves"] = raw[e:e + 2048]
    parts["accounts_root"] = raw[e + 2048:e + 2080]
    parts["root_ok"] = raw[e + 2080:e + 2081]
    parts["root"] = raw[e + 2081:e + 2113]
    parts["state"] = raw[e + 2113:]
    return parts


# ---- Vector cases ------------------------------------------------------------------------------

def vector_cases():
    out = []
    for v in parse_vectors(VECTORS.read_text()):
        t, imp, f = v["terms"], v["import"], v["final"]
        terms = (int(t["lo_value"]), int(t["value_per_tick"]), int(t["k"]))
        out.append((Case(f"vector {v['name']}", int(f["market"]), int(f["executed"]), bytes.fromhex(f["digest"]),
                         terms, v["rows"], [], passing=(int(imp["position"]), int(imp["source"]), int(imp["value"]))),
                    v))
    return out


def check_vector(case, v, raw):
    """The stored vector's own fields against an output; returns a list of differences."""
    p = split(case, raw)
    bad = []
    state = p["state"]
    s = struct.unpack_from("<Q", state, 44 + 1 + 8 + 1 + 8 + 8)[0]
    if s != v["s"]:
        bad.append(f"s {s} != {v['s']}")
    rows_at = 44 + 34 + 8
    count = struct.unpack_from("<I", state, 44 + 34 + 4)[0]
    rows_at += 19 * count
    for a in range(ACCOUNTS):
        got = state[rows_at + 16 * a:rows_at + 16 * a + 16]
        want = bytes.fromhex(v["settled"][a][1]) if a in v["settled"] else bytes(16)
        if got != want:
            bad.append(f"row {a}")
    for g in range(ACCOUNTS // GROUP):
        if p["leaves"][32 * g:32 * g + 32].hex() != v["leaves"][g]:
            bad.append(f"leaf {g}")
    if p["accounts_root"].hex() != v["accounts_root"]:
        bad.append("accounts_root")
    if p["root"].hex() != v["final"]["root"]:
        bad.append("final root")
    return bad


# ---- Generated cases -------------------------------------------------------------------------

FAMILIES = ("random", "extreme", "close-settle", "settle-only", "second", "malformed")


def r64(rng):
    return rng.randrange(1 << 64)


def r_i64(rng):
    return rng.choice([rng.randrange(-(1 << 63), 1 << 63), rng.randrange(-1000, 1001),
                       rng.randrange(-(1 << 40), 1 << 40), I64MIN, I64MAX, I64MIN + 1, I64MAX - 1, -1, 1])


def r_terms(rng):
    r = rng.random()
    if r < 0.3:
        return (0, 200_000, 2_000)
    if r < 0.45:
        return (50_000_000, 1_000_000, 1)
    lo = rng.choice([0, rng.randrange(1 << 20), rng.randrange(1 << 40), r64(rng)])
    vpt = rng.choice([1, rng.randrange(1, 1 << 20), rng.randrange(1, 1 << 40), rng.randrange(1, 1 << 64)])
    k = rng.choice([1, 1 << 32, rng.randrange(1, 1 << 16), rng.randrange(1, (1 << 32) + 1)])
    return (lo, vpt, k)


def r_value(rng, terms):
    lo, vpt, k = terms
    top = lo + (TICKS - 1) * vpt
    v = rng.choice([r64(rng), lo, lo - 1, lo + 1, top, top - 1, top + 1, rng.randrange(lo, min(top, M64) + 1),
                    lo + rng.randrange(1, 4) * vpt - 1, 0, M64])
    return min(max(v, 0), M64)


def fill_rows(rng, trades):
    rows = {}
    for _ in range(trades):
        b, s = rng.randrange(ACCOUNTS), rng.randrange(ACCOUNTS)
        q = rng.choice([rng.randrange(1, 100), rng.randrange(1, 1 << 32)])
        p = rng.randrange(TICKS)
        if b == s:
            continue
        nb, cb = rows.get(b, (0, 0))
        ns, cs = rows.get(s, (0, 0))
        new = (nb + q, cb - q * p, ns - q, cs + q * p)
        if not all(I64MIN <= x <= I64MAX for x in new):
            continue
        rows[b], rows[s] = new[:2], new[2:]
    return {a: r for a, r in rows.items() if r != (0, 0)}


def any_rows(rng):
    count = rng.choice([0, 1, rng.randrange(1, 64), rng.randrange(1, ACCOUNTS + 1), ACCOUNTS])
    rows = {a: (r_i64(rng), r_i64(rng)) for a in rng.sample(range(ACCOUNTS), count)}
    return {a: r for a, r in rows.items() if r != (0, 0)}


def r_rows(rng):
    return fill_rows(rng, rng.choice([0, 5, 200, 3000])) if rng.random() < 0.5 else any_rows(rng)


def r_book(rng, executed, n):
    if executed < (1 << 62):
        positions = rng.sample(range(1, executed + 1), n)
    else:
        positions = rng.sample(range(executed - 16 * ORDERS, executed + 1), n)
    prices = rng.choice([TICKS, 8, 1])
    base = rng.randrange(TICKS - prices + 1)
    orders = []
    for position in positions:
        side = rng.randrange(2)
        orders.append((side, base + rng.randrange(prices), position, rng.randrange(ACCOUNTS),
                       rng.choice([1, rng.randrange(1, 1000), rng.randrange(1, 1 << 32), (1 << 32) - 1])))
    orders.sort(key=lambda o: (o[0], o[1], o[2]))
    return orders


def r_market_size(rng):
    return rng.choice([0, 1, rng.randrange(1, 64), rng.randrange(1, ORDERS + 1), ORDERS])


def r_executed(rng, n):
    return rng.choice([n + rng.randrange(100), rng.randrange(n, 1 << 40), (1 << 62) + rng.randrange(1 << 20),
                       M64 - 64 - rng.randrange(1 << 10)]) if n else rng.choice([0, rng.randrange(1 << 40), M64 - 64])


def base(rng, name, terms=None, rows=None, orders=None):
    market = rng.choice([7, rng.randrange(1 << 32)])
    n = r_market_size(rng) if orders is None else orders
    executed = r_executed(rng, n)
    digest = bytes(rng.randrange(256) for _ in range(32))
    return Case(name, market, executed, digest, terms or r_terms(rng), r_rows(rng) if rows is None else rows,
                r_book(rng, executed, n) if n else [])


def close_row(rng, c):
    return tx(OP_CLOSE, c.market, target=rng.choice([r64(rng), rng.randrange(1000)]))


def settle_row(rng, c, value=None):
    return tx(OP_SETTLE, c.market, side=rng.randrange(2), target=rng.choice([r64(rng), rng.randrange(1000)]),
              r0=r_value(rng, c.terms) if value is None else value)


def order_row(rng, c):
    op = rng.choice([OP_LIMIT, OP_CANCEL])
    return tx(op, c.market, side=rng.randrange(2), account=rng.randrange(ACCOUNTS), price=rng.randrange(TICKS),
              qty=rng.randrange(1, 100), nonce=r64(rng), target=rng.randrange(1 << 20))


def corrupt(rng, c, raw):
    f = decode_tx(raw)
    close = f["op"] == OP_CLOSE
    choices = ["version", "flags", "market", "account", "price", "qty", "pad", "nonce", "r1", "r2", "op"]
    choices += ["side", "r0"] if close else ["side"]
    k = rng.choice(choices)
    if k == "market":
        f[k] = (c.market + rng.randrange(1, 1 << 32)) % (1 << 32)
    elif k == "op":
        f[k] = rng.choice([0, 5, 6, 255, rng.randrange(5, 256)])
    elif k == "side":
        f[k] = rng.randrange(1, 256) if close else rng.randrange(2, 256)
    elif k in ("version", "flags"):
        f[k] = rng.randrange(1, 256)
    elif k in ("nonce", "r0", "r1", "r2"):
        f[k] = rng.randrange(1, 1 << 64)
    else:
        f[k] = rng.randrange(1, 1 << 32)
    return TX.pack(*(f[x] for x in FIELDS))


def corrupt_order(rng, c, raw):
    f = decode_tx(raw)
    k = rng.choice(["version", "flags", "market", "account", "side", "price", "qty", "pad", "r0", "op", "none"])
    if k == "version" or k == "flags":
        f[k] = rng.randrange(1, 256)
    elif k == "market":
        f[k] = (c.market + 1) % (1 << 32)
    elif k == "account":
        f[k] = rng.randrange(ACCOUNTS, 1 << 32)
    elif k == "side":
        f[k] = rng.randrange(2, 256)
    elif k == "price":
        f[k] = rng.randrange(TICKS, 1 << 32)
    elif k == "qty":
        f[k] = 0
    elif k == "pad":
        f[k] = 1
    elif k == "r0":
        f[k] = 1
    elif k == "op":
        f[k] = rng.choice([0, 7, 255])
    return TX.pack(*(f[x] for x in FIELDS))


def case_random(rng, name):
    c = base(rng, name)
    c.events = [settle_row(rng, c)] if rng.random() < 0.5 else [close_row(rng, c), settle_row(rng, c)]
    return c


def case_extreme(rng, name):
    kind = rng.randrange(6)
    if kind == 0:   # the value at its edges
        c = base(rng, name)
        lo, vpt, k = c.terms
        top = lo + (TICKS - 1) * vpt
        v = rng.choice([x for x in (lo - 1, lo, lo + 1, top - 1, top, top + 1, 0, M64) if 0 <= x <= M64])
        c.events = [settle_row(rng, c, v)]
    elif kind == 1:  # rows at the i64 edges, k and value_per_tick at theirs
        edge = [I64MIN, I64MAX, I64MIN + 1, I64MAX - 1, -1, 1, 0]
        rows = {a: (rng.choice(edge), rng.choice(edge)) for a in rng.sample(range(ACCOUNTS), rng.choice([2, 64, ACCOUNTS]))}
        rows = {a: r for a, r in rows.items() if r != (0, 0)}
        terms = (rng.choice([0, r64(rng)]), rng.choice([1, M64, 200_000]), rng.choice([1, 1 << 32]))
        c = base(rng, name, terms=terms, rows=rows)
        c.events = [settle_row(rng, c, rng.choice([M64, 0, r64(rng)]))]
    elif kind == 2:  # full order table
        c = base(rng, name, orders=ORDERS)
        c.events = [settle_row(rng, c)] if rng.random() < 0.5 else [close_row(rng, c), settle_row(rng, c)]
    elif kind == 3:  # empty market
        c = base(rng, name, rows={}, orders=0)
        c.events = [settle_row(rng, c)] if rng.random() < 0.5 else [close_row(rng, c), settle_row(rng, c)]
    elif kind == 4:  # every account at the i64 edge
        rows = {a: (rng.choice([I64MIN, I64MAX]), rng.choice([I64MIN, I64MAX])) for a in range(ACCOUNTS)}
        c = base(rng, name, terms=(0, 1, 1 << 32), rows=rows, orders=rng.choice([0, ORDERS]))
        c.events = [settle_row(rng, c, M64)]
    else:            # stream position near the top of u64
        c = base(rng, name, orders=rng.choice([0, 1, ORDERS]))
        c.executed = max(c.executed, M64 - 8)
        c.orders = r_book(rng, c.executed, len(c.orders))
        c.events = [close_row(rng, c), settle_row(rng, c)]
    return c


def case_close_settle(rng, name):
    c = base(rng, name)
    c.events = [close_row(rng, c), settle_row(rng, c)]
    return c


def case_settle_only(rng, name):
    c = base(rng, name)
    c.events = [settle_row(rng, c)]
    return c


def case_second(rng, name):
    c = base(rng, name)
    pick = rng.randrange(7)
    s1, s2 = settle_row(rng, c), settle_row(rng, c)
    c.events = [
        [s1, s2], [close_row(rng, c), s1, s2], [s1, close_row(rng, c)], [close_row(rng, c), close_row(rng, c), s1],
        [close_row(rng, c), close_row(rng, c)], [s1, order_row(rng, c), s2],
        [close_row(rng, c), order_row(rng, c), s1, order_row(rng, c)],
    ][pick]
    return c


def case_malformed(rng, name):
    c = base(rng, name)
    pick = rng.randrange(4)
    if pick == 0:    # a bad import, then maybe a good one
        bad = corrupt(rng, c, rng.choice([close_row(rng, c), settle_row(rng, c)]))
        c.events = [bad] + ([settle_row(rng, c)] if rng.random() < 0.6 else [])
    elif pick == 1:  # bad imports on a closed market, then the settle
        c.events = [close_row(rng, c), corrupt(rng, c, settle_row(rng, c)), corrupt(rng, c, close_row(rng, c)),
                    settle_row(rng, c)]
    elif pick == 2:  # order rows, well-formed or not, on a closed or final market
        first = rng.choice([[close_row(rng, c)], [settle_row(rng, c)]])
        c.events = first + [corrupt_order(rng, c, order_row(rng, c)) for _ in range(rng.randrange(1, 4))]
    else:            # a bad import on a final market
        c.events = [settle_row(rng, c), corrupt(rng, c, rng.choice([close_row(rng, c), settle_row(rng, c)]))]
    return c


GENERATORS = dict(zip(FAMILIES, (case_random, case_extreme, case_close_settle, case_settle_only, case_second,
                                 case_malformed)))


def differential_cases(seed, count):
    rng = random.Random(seed)
    return [GENERATORS[FAMILIES[i % len(FAMILIES)]](rng, f"{FAMILIES[i % len(FAMILIES)]} {seed}/{i}")
            for i in range(count)]


def self_check():
    """The reference against the stored vectors and the format-2 model."""
    for case, v in vector_cases():
        bad = check_vector(case, v, run(case))
        assert not bad, (case.name, bad)
    st = State(Case("x", 7, 9, bytes(32), (0, 200_000, 2_000), {3: (1, -5)}, [(0, 5, 2, 3, 4)]))
    balances = {a: struct.unpack("<qq", st.rows[a]) for a in range(ACCOUNTS)}
    assert rows_leaf("amoeba/tensor/accounts-leaf/v2", 0, st.rows) == F2.accounts_leaf(0, balances)
    return True


if __name__ == "__main__":
    self_check()
    print("settle reference: the 6 stored vectors reproduce")
