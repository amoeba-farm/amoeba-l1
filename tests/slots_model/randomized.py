"""Seeded random states, sections and request streams for the property tests and vectors."""
import random

from slots_model import reference as R
from slots_model.reference import ASK, BID, Entry, Guard

MODELS = [bytes([0x10 + i]) * 32 for i in range(4)]


def random_guard(rng: random.Random, valid_bias=0.9):
    g = Guard(ref=rng.choice([1, 1, 1, 3, 2]), levels_max=rng.randint(1, 8), band=rng.choice([1, 10, 40, 40, 1023]),
              jump_bound=rng.choice([0, 2, 10, 50, 1023]), max_size=rng.choice([1, 5, 50, 2**32 - 1]),
              position_limit=rng.choice([0, 3, 20, 200, 2**32 - 1, 2**32 - 1]), lapse=rng.choice([1, 3, 1000, 1000, 2**32 - 1]),
              max_age=rng.choice([0, 1, 5, 2**32 - 1]), flags=rng.choice([1] * 9 + [0]))
    if rng.random() > valid_bias:
        field = rng.choice(["version", "flags", "ref", "levels_max", "band", "jump_bound", "max_size", "lapse",
                            "reserved"])
        bad = {"version": 2, "flags": 4, "ref": 0, "levels_max": 9, "band": 0, "jump_bound": 1024, "max_size": 0,
               "lapse": 0, "reserved": 1}[field]
        g = Guard(**{**g.__dict__, field: bad})
    return g


def random_state(rng: random.Random, slots=6, capacity=None):
    s = R.State()
    if capacity:
        s.market.capacity = capacity
    centre = rng.randint(50, 970)
    for i in range(rng.randint(0, 12) if rng.random() < 0.2 else rng.randint(2, 12)):
        side = rng.choice([BID, ASK]) if i >= 2 else i
        price = centre - rng.randint(1, 30) if side == BID else centre + rng.randint(0, 30)
        R.apply_trade(s, R.tx_bytes(R.OP_LIMIT, side, max(0, min(1023, price)), rng.randint(1, 9),
                                    rng.randint(0, 7)))
    for slot in sorted(rng.sample(range(R.SLOT_BANK), slots)):
        owner = rng.randint(0, 7)
        R.assign_slot(s, slot, owner)
        R.apply_slot_request(s, owner, R.SLOT_GUARD, R.body_guard(slot, 1, random_guard(rng).encode()))
        if rng.random() < 0.9:
            R.apply_slot_request(s, owner, R.SLOT_ACTIVATE, R.body_activate(slot, 2, rng.choice(MODELS)))
    for _ in range(rng.randint(1, 4)):
        s, _ = R.slot_epilogue(s, random_section(rng, s))
        churn(rng, s, quiet=True)
    if capacity:
        s.market.capacity = max(s.market.live(), s.market.capacity) if capacity is True else capacity
    return s


def random_entry(rng, s, slot, levels=None):
    rec = s.bank.slots[slot]
    levels = rng.randint(0, 8) if levels is None else levels
    r = R.outside_mid(s.market) or rng.randint(0, 1023)

    def quote(side):
        if rng.random() < 0.15:
            return (0, 0)
        if rng.random() < 0.1:
            return (rng.randint(0, 65535), rng.randint(0, 2**32 - 1))
        off = rng.randint(0, 25)
        return (max(0, min(1023, r - off if side == BID else r + off)), rng.choice([1, 2, 5, 20, 60]))

    model = rec.model[:8] if rng.random() < 0.85 else rng.choice(MODELS)[:8]
    pos = s.market.executed - rng.choice([0, 0, 0, 1, 3, 10]) if s.market.executed > 10 else s.market.executed
    return Entry(slot, 1 if rng.random() < 0.08 else 0, levels, model, max(0, pos), 0, rng.randint(0, 99),
                 bytes(rng.getrandbits(8) for _ in range(32)),
                 tuple(quote(BID) for _ in range(levels)), tuple(quote(ASK) for _ in range(levels)))


def random_section(rng, s, p=0.7):
    assigned = [i for i, r in enumerate(s.bank.slots) if r.owner != R.NO_OWNER]
    extra = rng.sample(range(R.SLOT_BANK), 1) if rng.random() < 0.1 else []
    slots = sorted({i for i in assigned if rng.random() < p} | set(extra))
    return R.encode_section([random_entry(rng, s, i) for i in slots])


def churn(rng, s, quiet=False):
    """A few outside requests between points: trades that may hit slot quotes, cancels."""
    for _ in range(rng.randint(0, 2 if quiet else 4)):
        roll = rng.random()
        if roll < 0.7:
            mid = R.outside_mid(s.market) or 512
            R.apply_trade(s, R.tx_bytes(R.OP_LIMIT, rng.choice([BID, ASK]),
                                        max(0, min(1023, mid + rng.randint(-15, 15))), rng.randint(1, 8),
                                        rng.randint(0, 7)))
        elif roll < 0.85:
            outside = [(sd, p, o) for (sd, p), lv in s.market.book.items() for o in lv]
            if outside:
                sd, p, o = rng.choice(outside)
                R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, sd, p, 0, o[1], target=o[0]))
        else:
            assigned = [i for i, r in enumerate(s.bank.slots) if r.owner != R.NO_OWNER]
            if assigned:
                slot = rng.choice(assigned)
                rec = s.bank.slots[slot]
                kind = rng.choice([R.SLOT_GUARD, R.SLOT_ACTIVATE, R.SLOT_DISABLE])
                seq = rec.seq + rng.choice([0, 1, 1, 1])
                body = {R.SLOT_GUARD: lambda: R.body_guard(slot, seq, random_guard(rng).encode()),
                        R.SLOT_ACTIVATE: lambda: R.body_activate(slot, seq, rng.choice(MODELS), rng.random() < 0.3),
                        R.SLOT_DISABLE: lambda: R.body_disable(slot, seq)}[kind]()
                R.apply_slot_request(s, rec.owner, kind, body)
