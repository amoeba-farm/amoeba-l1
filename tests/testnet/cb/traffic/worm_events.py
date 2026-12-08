#!/usr/bin/env python3
"""WORM and WORM_PLACE events: encoders and the independent reference (docs/worm.md).

The CPU statement of crates/tensor-gpu/worm/worm.cuh and worm_auth.cuh apply_worm, on traffic/oracle.py's Book:
the same checks in the same order, the same guard (spec 2 section 3.3), the same cancels and post-only placements,
the same result head. Pure Python plus `cryptography` for the sender's Ed25519 signature.

A TC_CREDIT market (docs/markets.md): while the book's credit owner (the house worm's
account) has a line L > 0, a WORM_PLACE quote of that owner also needs the carry rule, carry_min = C + k*T*max(0, n) -
max(drop_bids, drop_asks) >= 0 (C = row - L, n its net lots), exact over the section's quotes (its resting ones, in
placement order, and this one) with the owner's other resting orders counted in full; a quote that fails is omitted
like one that fails the funded check (`carries`).

The oracle mark (worm.cuh Mark and reference): the guard's reference R is the outside mid
when both sides have an outside order, else the table's mark (the last OP_ORACLE_PRICE import, as a tick) when it was
applied at most the slot's max_age positions ago, else absent. `Table.set_mark` is the import's effect
(settle/chain_auth.cuh apply_import); an import whose n is not above the mark's is refused (MARK_NOT_NEWER).

  python3 -B worm_events.py selftest
"""
import hashlib
import struct
import sys
from bisect import bisect_left, insort
from dataclasses import dataclass, field

WORM_KIND, PLACE_KIND = 13, 14          # crates/tensor-gpu/worm/worm.cuh (10 OPEN, 11 KEY, 12 the bridge deposit)
SLOTS, LEVELS, QUOTES, SENDERS, HEAD = 256, 8, 16, 4, 104
WORM_FIXED, QUOTE_BYTES, PLACE_BODY = 68, 6, 16
NO_OWNER, TICKS, ORDERS = 0xFFFFFFFF, 1024, 4096
T = TICKS - 1
PLACED, OMITTED, PLANNED, UNCHANGED, WITHDRAWN = 4, 5, 6, 7, 8
MARK_NOT_NEWER = 17                      # worm.cuh: an OP_ORACLE_PRICE import whose n is not above the mark's
# auth::Admission (protocol/auth.cuh)
APPLIED, MALFORMED, WRONG_GENESIS, WRONG_MARKET, UNKNOWN_ACCOUNT, BAD_SIGNATURE = 0, 2, 3, 4, 5, 6
ALREADY_EXECUTED, NONCE_EXPIRED = 14, 15
AUTH_DOMAIN = b'amoeba/tensor/auth/v1'.ljust(32, b'\0')
REQUEST_DOMAIN = b'amoeba/tensor/request/v1'.ljust(32, b'\0')
TABLE_DOMAIN = b'amoeba/tensor/worm-table/v1'.ljust(32, b'\0')


def header(genesis, kind, market, account, nonce, session, body_len):
    return (AUTH_DOMAIN + genesis + struct.pack('<IIIIQQII', kind, market, account, 0, nonce, session, body_len, 0))


def encode_worm(genesis, market, owner, seq, sender, slot, model, state_position, quotes_bid, quotes_ask,
                sign, withdraw=False, state_id=b'\0' * 8, card_time=0, digest=b'\0' * 32):
    """quotes_bid/ask: [(price, size)] by level (size 0: none). sign(message) -> 64-byte Ed25519 signature."""
    levels = max(len(quotes_bid), len(quotes_ask))
    bids = list(quotes_bid) + [(0, 0)] * (levels - len(quotes_bid))
    asks = list(quotes_ask) + [(0, 0)] * (levels - len(quotes_ask))
    body = (struct.pack('<HBB', slot, 1 if withdraw else 0, levels) + model + struct.pack('<Q', state_position) +
            state_id + struct.pack('<Q', card_time) + digest +
            b''.join(struct.pack('<HI', p, s) for p, s in bids + asks))
    signed = header(genesis, WORM_KIND, market, owner, seq, sender, len(body)) + body
    return signed + struct.pack('<H', 64) + sign(signed)


def encode_place(genesis, market, owner, slot, index, seq):
    body = struct.pack('<HBBQI', slot, index, 0, seq, 0)
    return header(genesis, PLACE_KIND, market, owner, 0, 0, len(body)) + body + struct.pack('<H', 0)


def places_for(worm_row):
    """The WORM_PLACE events that follow a WORM: one per quote of the section with a size, in index order (what the
    leader writes; nothing it could choose)."""
    genesis, market, owner = worm_row[32:64], *struct.unpack_from('<II', worm_row, 68)
    seq = struct.unpack_from('<Q', worm_row, 80)[0]
    body = worm_row[HEAD:]
    slot, flags, levels = struct.unpack_from('<HBB', body)
    if flags & 1:
        return []
    out = []
    for i in range(2 * levels):
        _, size = struct.unpack_from('<HI', body, WORM_FIXED + QUOTE_BYTES * i)
        if size:
            out.append(encode_place(genesis, market, owner, slot, i, seq))
    return out


@dataclass
class Slot:
    owner: int = NO_OWNER
    home: int = 0
    model: bytes = b'\0' * 8
    levels_max: int = 0
    band: int = 0
    max_size: int = 0
    position_limit: int = 0
    max_age: int = 0
    last_seq: int = 0
    pending_seq: int = 0
    plan: list = field(default_factory=list)      # [[side, kept, price, size]]; kept 0xFF once placed
    unchanged: bool = False
    resting: list = field(default_factory=list)   # [(position, side, price)]


@dataclass
class Mark:
    """worm.cuh Mark: the oracle mark tick, the import's oracle position n and the stream position it applied at."""
    tick: int
    n: int
    position: int


class Table:
    def __init__(self, senders):
        self.slots = [Slot() for _ in range(SLOTS)]
        self.senders = senders                     # [Ed25519 verify(message, signature) -> bool] by validator
        self.mark = None                           # Mark, or None before the term's first OP_ORACLE_PRICE import

    def mark_reason(self, n):
        """0, or MARK_NOT_NEWER for an import of oracle position n (settle/chain_auth.cuh apply_import)."""
        return MARK_NOT_NEWER if self.mark is not None and n <= self.mark.n else 0

    def set_mark(self, tick, n, position):
        """An applied OP_ORACLE_PRICE import (its reason OK): the mark (tick held to the grid) at that position."""
        self.mark = Mark(min(tick, TICKS - 1), n, position)

    def assign(self, slot, owner, home, model, levels_max, band, max_size, position_limit, max_age, resting=()):
        """`resting`: the term's opening book ([{position, account, side, price}]); a carried book's orders of the owner
        become the slot's resting quotes (core_b_worm_guard.cuh tc_live_sink_worm_assign: bids then asks, price
        ascending, oldest first, at most QUOTES)."""
        s = self.slots[slot] = Slot(owner, home, model, levels_max, band, max_size, position_limit, max_age)
        mine = sorted((o['side'], o['price'], o['position']) for o in resting if o['account'] == owner)
        s.resting = [(position, side, price) for side, price, position in mine[:QUOTES]]


def other_best(book, side, owner):
    prices = book.prices[side]
    walk = reversed(prices) if side == 0 else prices
    for p in walk:
        if any(o[1] != owner for o in book.levels[(side, p)]):
            return p
    return None


ANCHOR_TICKS = 1   # worm.cuh ANCHOR_TICKS


def reference(book, table, slot):
    """worm.cuh reference: the fresh mark (applied at most slot.max_age positions ago), the outside mid moving it at most
    ANCHOR_TICKS when both sides have an outside order (held to the grid); no fresh mark: None (security finding 1)."""
    m = table.mark
    if m is None or not (m.position <= book.pos and book.pos - m.position <= slot.max_age):
        return None
    b, a = other_best(book, 0, slot.owner), other_best(book, 1, slot.owner)
    if b is None or a is None:
        return m.tick
    return min(max((b + a) // 2, m.tick - ANCHOR_TICKS, 0), m.tick + ANCHOR_TICKS, TICKS - 1)


def guard(slot, body, r, net):
    levels = body[3]
    n, plan, kept, bids, asks = 2 * levels, [], 0, net, net
    for i in range(n):
        side, level = (0, i) if i < levels else (1, i - levels)
        price, size = struct.unpack_from('<HI', body, WORM_FIXED + QUOTE_BYTES * i)
        q = [side, 0, price, size]
        plan.append(q)
        if not size or level >= slot.levels_max or price >= TICKS or size > slot.max_size or r is None:
            continue
        if abs(price - r) > slot.band:
            continue
        if side == 0:
            if bids + size > slot.position_limit:
                continue
            bids += size
        else:
            if asks - size < -slot.position_limit:
                continue
            asks -= size
        q[1] = 1
        kept += 1
    return plan, kept


def unlink(book, side, price, position):
    level = book.levels.get((side, price))
    if not level:
        return False
    for i, o in enumerate(level):
        if o[0] == position:
            level.pop(i)
            book.orders -= 1
            book.agg[o[1]][2 * side] -= o[2]
            book.agg[o[1]][2 * side + 1] -= o[2] * price
            if not level:
                del book.levels[(side, price)]
                del book.prices[side][bisect_left(book.prices[side], price)]
            return True
    return False


def carries(book, slot, side, price, size):
    """The carry rule (docs/markets.md) for placing (side, price, size) of `slot`: True
    unless the slot's owner is the book's credit owner with a line L > 0 and carry_min < 0. The section's quotes are the
    slot's resting ones (placed earlier in this section, at their remaining lots) and this one, exact: the drop of a
    one-sided fill of the highest-priced min(B, max(0, -n)) bid lots (k * price each) or the lowest-priced
    min(A, max(0, n)) ask lots (k * (T - price) each); every other resting order of the owner counts in full
    (SB_other on the bid side, T * A_other - SA_other on the ask side)."""
    owner, limit = slot.owner, getattr(book, 'credit_limit', 0)
    if not limit or owner != getattr(book, 'credit_owner', NO_OWNER):
        return True
    net, row = book.rows[owner][:2]
    bids, asks = [], []
    for position, s, p in slot.resting:
        o = book.resting(s, p, position)
        if o is not None:
            (bids if s == 0 else asks).append((p, o[2]))
    b, sb, a, sa = book.agg[owner]
    other_sb = sb - sum(p * q for p, q in bids)
    other_a, other_sa = a - sum(q for _, q in asks), sa - sum(p * q for p, q in asks)
    (bids if side == 0 else asks).append((price, size))
    drop_bids, left = other_sb, max(0, -net)
    for p, q in sorted(bids, reverse=True):              # the highest-priced bid lots first
        take = min(q, left)
        drop_bids, left = drop_bids + take * p, left - take
    drop_asks, left = T * other_a - other_sa, max(0, net)
    for p, q in sorted(asks):                            # the lowest-priced ask lots first
        take = min(q, left)
        drop_asks, left = drop_asks + take * (T - p), left - take
    return (row - limit) + book.k * (T * max(0, net) - max(drop_bids, drop_asks)) >= 0


def apply(book, table, genesis, market, row):
    """(admission, head) with head = (position, status, fills, filled, rested, notional) as the GPU's result.trade
    (fills always 0: a worm event has no fill records; the reference R, or a quote's price, rides in notional, so a
    row proof can take fills as their count); the book and table change only for APPLIED."""
    if len(row) < HEAD + 2 or row[:32] != AUTH_DOMAIN:
        return MALFORMED, None
    kind, mkt, account, zero, seq, sender, body_len, zero2 = struct.unpack_from('<IIIIQQII', row, 64)
    body = row[HEAD:HEAD + body_len]
    signed_len = HEAD + body_len
    if zero or zero2 or body_len > 1024 or len(row) < signed_len + 2:
        return MALFORMED, None
    sig_len = struct.unpack_from('<H', row, signed_len)[0]
    if len(row) != signed_len + 2 + sig_len:
        return MALFORMED, None
    if kind == WORM_KIND:
        if body_len < WORM_FIXED or body[3] > LEVELS or body_len != WORM_FIXED + 2 * body[3] * QUOTE_BYTES or \
                body[2] & ~1 or sig_len != 64 or sender >= SENDERS or not seq:
            return MALFORMED, None
    elif kind == PLACE_KIND:
        if body_len != PLACE_BODY or sig_len or seq or sender or body[3] or struct.unpack_from('<I', body, 12)[0]:
            return MALFORMED, None
    else:
        return MALFORMED, None
    slot_no = struct.unpack_from('<H', body)[0]
    if slot_no >= SLOTS:
        return MALFORMED, None
    if row[32:64] != genesis:
        return WRONG_GENESIS, None
    if mkt != market:
        return WRONG_MARKET, None
    slot = table.slots[slot_no]
    if slot.owner == NO_OWNER or account != slot.owner:
        return UNKNOWN_ACCOUNT, None
    position = book.pos + 1
    if kind == WORM_KIND:
        if sender != slot.home:
            return BAD_SIGNATURE, None
        if seq <= slot.last_seq:
            return ALREADY_EXECUTED, None
        if body[4:12] != slot.model:
            return MALFORMED, None
        state_position = struct.unpack_from('<Q', body, 12)[0]
        if state_position > book.pos or book.pos - state_position > slot.max_age:
            return NONCE_EXPIRED, None
        if not table.senders[sender](row[:signed_len], row[signed_len + 2:]):
            return BAD_SIGNATURE, None
        r = reference(book, table, slot)
        withdraw = body[2] & 1
        if withdraw:
            plan, kept = [[0, 0, 0, 0] for _ in range(2 * body[3])], 0
        else:
            plan, kept = guard(slot, body, r, book.rows[slot.owner][0])
        same = not withdraw and same_set(book, slot, plan)
        cancelled = 0
        if not same:
            for position_, side, price in slot.resting:
                cancelled += unlink(book, side, price, position_)
            slot.resting = []
        slot.plan, slot.unchanged, slot.last_seq, slot.pending_seq = plan, same, seq, seq
        book.pos += 1
        status = WITHDRAWN if withdraw else UNCHANGED if same else PLANNED
        return APPLIED, (position, status, 0, kept, cancelled, 0xFFFFFFFF if r is None else r)
    index = body[2]
    pseq = struct.unpack_from('<Q', body, 4)[0]
    if not slot.pending_seq or pseq != slot.pending_seq or index >= len(slot.plan) or not slot.plan[index][3]:
        return MALFORMED, None
    if any(q[3] and q[1] != 0xFF for q in slot.plan[:index]) or slot.plan[index][1] == 0xFF:
        return MALFORMED, None
    side, kept, price, size = slot.plan[index]
    status = OMITTED
    if slot.unchanged:
        status = UNCHANGED
    elif kept:
        opp = book.best(side ^ 1)
        crosses = opp is not None and (price >= opp if side == 0 else price <= opp)
        agg = list(book.agg[slot.owner])
        agg[2 * side] += size
        agg[2 * side + 1] += size * price
        funded = book.free(slot.owner, agg=agg) >= 0 and carries(book, slot, side, price, size)
        if not crosses and book.orders < book.capacity and funded and len(slot.resting) < QUOTES:
            level = book.levels.get((side, price))
            if level is None:
                level = book.levels[(side, price)] = []
                insort(book.prices[side], price)
            level.append([position, slot.owner, size])
            book.orders += 1
            book.agg[slot.owner][2 * side] += size
            book.agg[slot.owner][2 * side + 1] += size * price
            slot.resting.append((position, side, price))
            status = PLACED
    slot.plan[index][1] = 0xFF
    book.pos += 1
    return APPLIED, (position, status, 0, size, index, price)


def same_set(book, slot, plan):
    want = [(q[0], q[2], q[3]) for q in plan if q[1]]
    have = []
    for position, side, price in slot.resting:
        o = book.resting(side, price, position)
        if o is None:
            return False
        have.append((side, price, o[2]))
    return want == have


def selftest():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
    from oracle import Book
    keys = [Ed25519PrivateKey.from_private_bytes(bytes([90 + v]) * 32) for v in range(SENDERS)]

    def verifier(v):
        pub = keys[v].public_key()

        def check(message, signature):
            try:
                pub.verify(signature, message)
                return True
            except Exception:
                return False
        return check
    genesis, market, owner, model = bytes(range(32)), 1, 7, b'\x11' * 8
    book = Book(2000, 1000, 700000, accounts=16)
    for a in range(16):
        book.rows[a][1] = 10 ** 12
    book.apply(('limit', 1, 0, 500, 5))                      # outside bid 500 x 5
    book.apply(('limit', 2, 1, 510, 5))                      # outside ask 510 x 5
    t = Table([verifier(v) for v in range(SENDERS)])
    t.assign(0, owner, 1, model, 8, 64, 1000, 500, 1000)
    t.set_mark(505, 1, book.pos)                             # the mark at the outside mid: R = 505
    w = encode_worm(genesis, market, owner, 1, 1, 0, model, book.pos, [(504, 10), (503, 20), (430, 30)],
                    [(506, 10), (507, 2000), (509, 0)], keys[1].sign)
    adm, head = apply(book, t, genesis, market, w)
    assert adm == APPLIED and head[1] == PLANNED and head[5] == 505 and head[3] == 3, head   # 430: band, 2000: size
    places = places_for(w)
    assert len(places) == 5
    heads = [apply(book, t, genesis, market, p) for p in places]
    assert [h[1][1] for h in heads] == [PLACED, PLACED, OMITTED, PLACED, OMITTED], heads
    assert book.resting(0, 504, heads[0][1][0]) and book.resting(1, 506, heads[3][1][0])
    # the same section again: seq must grow; a newer one with the same quotes is UNCHANGED (FIFO place kept)
    assert apply(book, t, genesis, market, w)[0] == ALREADY_EXECUTED
    w2 = encode_worm(genesis, market, owner, 2, 1, 0, model, book.pos, [(504, 10), (503, 20), (430, 30)],
                     [(506, 10), (507, 2000), (509, 0)], keys[1].sign)
    assert apply(book, t, genesis, market, w2)[1][1] == UNCHANGED
    # wrong sender, forged signature, out-of-order place
    w3 = encode_worm(genesis, market, owner, 3, 2, 0, model, book.pos, [(503, 10)], [(507, 10)], keys[2].sign)
    assert apply(book, t, genesis, market, w3)[0] == BAD_SIGNATURE                          # not the home
    w4 = encode_worm(genesis, market, owner, 3, 1, 0, model, book.pos, [(503, 10)], [(507, 10)], keys[2].sign)
    assert apply(book, t, genesis, market, w4)[0] == BAD_SIGNATURE                          # home, wrong key
    w5 = encode_worm(genesis, market, owner, 3, 1, 0, model, book.pos, [(503, 10)], [(507, 10)], keys[1].sign)
    assert apply(book, t, genesis, market, w5)[1][1] == PLANNED                             # cancels the old set
    assert book.resting(0, 504, heads[0][1][0]) is None
    p5 = places_for(w5)
    assert apply(book, t, genesis, market, p5[1])[0] == MALFORMED                         # index order
    assert [apply(book, t, genesis, market, p)[1][1] for p in p5] == [PLACED, PLACED]
    # a term opening on a carried book: the owner's resting orders become the slot's quotes, and its first WORM
    # cancels them (core_b_worm_guard.cuh tc_live_sink_worm_assign)
    carried = [dict(position=o[0], account=o[1], side=s, price=q) for (s, q), level in book.levels.items() for o in level]
    t2 = Table([verifier(v) for v in range(SENDERS)])
    t2.assign(0, owner, 1, model, 8, 64, 1000, 500, 1000, resting=carried)
    assert sorted(t2.slots[0].resting) == sorted(t.slots[0].resting) and len(t2.slots[0].resting) == 2
    w6 = encode_worm(genesis, market, owner, 1, 1, 0, model, book.pos, [(502, 10)], [(508, 10)], keys[1].sign)
    adm, head = apply(book, t2, genesis, market, w6)
    assert adm == APPLIED and head[1] == PLANNED and head[4] == 2, head            # both carried quotes cancelled
    credit_selftest(keys, verifier, genesis, market, owner, model)
    mark_selftest(keys, verifier, genesis, market, owner, model)
    print('{"worm_events_selftest": "passed"}')


def mark_selftest(keys, verifier, genesis, market, owner, model):
    """The oracle mark as the guard's reference (worm.cuh reference): no outside order, no mark: nothing kept (R absent,
    the notional 0xFFFFFFFF), the book stays empty; a mark at 600: a house0 ladder around it rests on both sides; a section past
    max_age positions after the mark: R absent again; an older mark import refused; an outside two-sided book far from
    the mark (security finding 1: 5-lot orders below it, then 1-lot orders above): R a tick from the mark, not its mid;
    with no fresh mark, R absent over a two-sided book too."""
    from oracle import Book
    book = Book(2000, 1000, 700000, accounts=16)
    for a in range(16):
        book.rows[a][1] = 10 ** 12
    t = Table([verifier(v) for v in range(SENDERS)])
    t.assign(0, owner, 1, model, 8, 64, 1000, 500, 40)          # max_age 40 positions
    ladder = ([(600 - 1 - l, 10 * (l + 1)) for l in range(8)], [(600 + 1 + l, 10 * (l + 1)) for l in range(8)])

    def section(seq, bids, asks):
        w = encode_worm(genesis, market, owner, seq, 1, 0, model, book.pos, bids, asks, keys[1].sign)
        adm, head = apply(book, t, genesis, market, w)
        assert adm == APPLIED, adm
        return head, [apply(book, t, genesis, market, x)[1][1] for x in places_for(w)]

    head, placed = section(1, *ladder)
    # nothing kept, nothing resting: the empty set unchanged (its places UNCHANGED), the book still empty
    assert head[1] == UNCHANGED and head[3] == 0 and head[5] == 0xFFFFFFFF and placed == [UNCHANGED] * 16, (head, placed)
    assert book.best(0) is None and book.best(1) is None
    assert t.mark_reason(1) == 0
    book.pos += 1                                                # the import's position
    t.set_mark(600, 1, book.pos)
    head, placed = section(2, *ladder)
    assert head[3] == 16 and head[5] == 600 and placed == [PLACED] * 16, (head, placed)
    assert book.best(0) == 599 and book.best(1) == 601 and other_best(book, 0, owner) is None
    assert t.mark_reason(1) == MARK_NOT_NEWER and t.mark_reason(2) == 0
    book.pos += 40 - (book.pos - t.mark.position) + 1             # one position past max_age after the mark
    head, placed = section(3, [(598, 10)], [(602, 10)])
    assert head[5] == 0xFFFFFFFF and head[4] == 16 and placed == [OMITTED, OMITTED], (head, placed)  # all withdrawn
    book.pos += 1
    t.set_mark(700, 2, book.pos)
    book.apply(('limit', 1, 0, 500, 5))                          # an outside two-sided book far below the mark:
    b1 = book.pos
    book.apply(('limit', 2, 1, 510, 5))                          # R = 699 (mark - 1), not its mid 505
    a1 = book.pos
    head, placed = section(4, [(504, 10), (698, 10)], [(506, 10), (700, 10)])
    # 504, 506: band of 699; bid 698 kept, crosses the outside ask 510 (post-only); ask 700 rests above the outside bid
    assert head[5] == 699 and head[3] == 2 and placed == [OMITTED, OMITTED, OMITTED, PLACED], (head, placed)
    book.apply(('cancel', 1, 0, 500, b1))
    book.apply(('cancel', 2, 1, 510, a1))
    head, placed = section(5, [(690, 10)], [])                   # no outside order: R the mark; the ask 700 cancelled
    assert head[5] == 700 and placed == [PLACED], (head, placed)
    book.apply(('limit', 1, 0, 1000, 1))                         # X's 1-lot pair far above the mark: R = 701
    book.apply(('limit', 2, 1, 1002, 1))
    head, placed = section(6, [(700, 10), (990, 10)], [(702, 10)])
    # 990: band of 701; bid 700 (at most the mark) rests below the outside ask 1002; ask 702 crosses the outside bid 1000
    assert head[5] == 701 and placed == [PLACED, OMITTED, OMITTED], (head, placed)
    book.pos += 40 + 1                                           # past max_age after the mark: R absent, the book two-sided
    head, placed = section(7, [(700, 10)], [(702, 10)])
    assert head[5] == 0xFFFFFFFF and head[3] == 0 and placed == [OMITTED, OMITTED], (head, placed)


def credit_selftest(keys, verifier, genesis, market, owner, model):
    """The carry rule at WORM_PLACE (docs/markets.md), expectations computed by hand: k =
    2,000, T = 1,023, the owner's line L = 10^9 far above every quote's cost, so each omission below is the carry rule's
    (the funded check passes), bid side and ask side, cumulative in placement order, another resting order counted in
    full; then the line import clamped at exposure and the owner's own TRADE refused."""
    from oracle import Book, CREDIT_OWNER

    def run(book, t, seq, bids, asks):
        b, a = other_best(book, 0, owner), other_best(book, 1, owner)
        t.set_mark((b + a) // 2, seq, book.pos)            # a fresh mark at the outside mid: R as these cases compute it
        w = encode_worm(genesis, market, owner, seq, 1, 0, model, book.pos, bids, asks, keys[1].sign)
        adm, head = apply(book, t, genesis, market, w)
        assert adm == APPLIED and head[1] == PLANNED, head
        return [apply(book, t, genesis, market, x)[1][1] for x in places_for(w)]

    def fresh(cash):
        book = Book(2000, 1000, 700000, accounts=16)
        for a in range(16):
            book.rows[a][1] = 10 ** 12
        book.rows[owner][1] = cash
        book.total = 15 * 10 ** 12 + cash
        book.credit_owner = owner
        t = Table([verifier(v) for v in range(SENDERS)])
        t.assign(0, owner, 1, model, 8, 64, 1000, 500, 1000)
        return book, t

    # Bid side. Cash 200,000, L = 10^9 (row 1,000,200,000). Outside 440 / 460 (R 450): the worm asks 450 x 10 (n = 0:
    # no drop, carry_min = C = 200,000: placed); account 3 buys them: n = -10, row + 9,000,000, C = 9,200,000.
    book, t = fresh(200_000)
    assert book.apply(('credit', 10 ** 9)) == [0, 0, 0, 0, 0, 10 ** 9]
    book.apply(('limit', 1, 0, 440, 5))
    b1 = book.pos
    book.apply(('limit', 2, 1, 460, 5))
    a1 = book.pos
    assert run(book, t, 1, [], [(450, 10)]) == [PLACED]
    assert book.apply(('limit', 3, 0, 450, 10)) == [0, 0, 1, 10, 0, 4500]
    assert book.rows[owner][:2] == [-10, 1_009_200_000]
    book.apply(('cancel', 1, 0, 440, b1))
    book.apply(('cancel', 2, 1, 460, a1))
    book.apply(('limit', 1, 0, 500, 5))
    book.apply(('limit', 2, 1, 510, 5))                     # R = 505
    # carry_min = 9,200,000 - 2,000 * (the highest min(B, 10) bid lots' prices):
    #   504 x 10: 5,040 -> 10,080,000: -880,000, omitted (funded: bid_gain = 1,023 * 10 - 5,040 >= 0, reserve 0)
    #   503 x 9: 4,527 -> 9,054,000: 146,000, placed
    #   502 x 5 after 503 x 9: 9 * 503 + 1 * 502 = 5,029 -> 10,058,000: omitted (cumulative)
    #   ask 506 x 10 at n = -10: drop_asks 0, drop_bids 9,054,000 (503 x 9): placed
    agg = list(book.agg[owner])
    agg[0], agg[1] = agg[0] + 10, agg[1] + 5040
    assert book.free(owner, agg=agg) >= 0
    assert run(book, t, 2, [(504, 10), (503, 9), (502, 5)], [(506, 10)]) == [OMITTED, PLACED, OMITTED, PLACED]

    # Ask side. Cash 2,000,000; before the line its own TRADE ask 600 x 1 (reserve 423 ticks). L = 10^9. Outside 540 /
    # 560 (R 550): the worm bids 555 x 10 (n = 0: drop_asks = the other order in full, 1,023 - 600 = 423 -> 846,000;
    # carry_min 1,154,000: placed); account 3 sells them: n = +10, row - 11,100,000, C = -9,100,000.
    book, t = fresh(2_000_000)
    assert book.apply(('limit', owner, 1, 600, 1)) == [0, 0, 0, 0, 1, 0]
    other = book.pos
    assert book.apply(('credit', 10 ** 9)) == [0, 0, 0, 0, 0, 10 ** 9]
    book.apply(('limit', 1, 0, 540, 5))
    b1 = book.pos
    book.apply(('limit', 2, 1, 560, 5))
    a1 = book.pos
    assert run(book, t, 1, [(555, 10)], []) == [PLACED]
    assert book.apply(('limit', 3, 1, 555, 10)) == [0, 0, 1, 10, 0, 5550]
    assert book.rows[owner][:2] == [10, 990_900_000]
    book.apply(('cancel', 1, 0, 540, b1))
    book.apply(('cancel', 2, 1, 560, a1))
    book.apply(('limit', 1, 0, 490, 5))
    book.apply(('limit', 2, 1, 510, 5))                     # R = 500
    # carry_min = C + k*T*10 = 11,360,000 - 2,000 * (423 + the lowest min(A, 10) ask lots' 1,023 - price):
    #   491 x 10: 10 * 532 = 5,320 (+ 423: 5,743 -> 11,486,000): omitted (without the other order 10,640,000 passes)
    #   495 x 6: 6 * 528 = 3,168 (3,591 -> 7,182,000): placed
    #   493 x 6 after 495 x 6: 6 * 530 + 4 * 528 = 5,292 (5,715 -> 11,430,000): omitted (cumulative)
    #   510 x 4 after 495 x 6: 6 * 528 + 4 * 513 = 5,220 (5,643 -> 11,286,000): placed
    assert run(book, t, 2, [], [(491, 10), (495, 6), (493, 6), (510, 4)]) == [OMITTED, PLACED, OMITTED, PLACED]
    # The line import clamped at exposure: free = row 990,900,000 (long: no lock; asks 600 x 1, 495 x 6, 510 x 4 sell
    # at most the 10 held lots plus one: ask_gain 5,610 - 1,023 >= 0, no reserve): L' = max(0, 10^9 - 990,900,000)
    # = 9,100,000, the owner's debt; its row 0.
    assert book.apply(('credit', 0)) == [0, 0, 0, 0, 0, 9_100_000]
    assert book.rows[owner][1] == 0 and book.credit_limit == 9_100_000
    assert book.apply(('limit', owner, 1, 520, 1)) == [1, CREDIT_OWNER, 0, 0, 0, 0]
    assert book.apply(('cancel', owner, 1, 600, other)) == [0, 0, 0, 0, 1, 0]


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        selftest()
    else:
        print(__doc__)
