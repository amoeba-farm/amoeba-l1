"""Shared helpers for the slot reference tests."""
from slots_model.reference import (ASK, BID, OP_CANCEL, OP_LIMIT, REF_MID, SLOT_ACTIVATE, SLOT_GUARD, CONTROL_OK,
                                   Entry, Guard, State, apply_slot_request, apply_trade, assign_slot,
                                   body_activate, body_guard, encode_section, slot_epilogue, tx_bytes)

MODEL_A = bytes([0x11]) * 32
MODEL_B = bytes([0x22]) * 32


def guard(**kw):
    base = dict(ref=REF_MID, levels_max=4, band=50, jump_bound=20, max_size=100, position_limit=1000,
                lapse=100, max_age=10)
    base.update(kw)
    return Guard(**base)


def limit(s, account, side, price, qty):
    return apply_trade(s, tx_bytes(OP_LIMIT, side, price, qty, account))


def cancel(s, account, side, price, target):
    return apply_trade(s, tx_bytes(OP_CANCEL, side, price, 0, account, target=target))


def book_state(bids=((1, 500, 5),), asks=((2, 510, 5),), capacity=None):
    """Outside orders: (account, price, qty) a side."""
    s = State()
    if capacity is not None:
        s.market.capacity = capacity
    for account, price, qty in bids:
        limit(s, account, BID, price, qty)
    for account, price, qty in asks:
        limit(s, account, ASK, price, qty)
    return s


def configure(s, slot, owner, g=None, model=MODEL_A, seq0=0, t=None, rules=None):
    """Assign and set up a slot by its owner's own requests."""
    kw = {} if rules is None else {"rules": rules}
    assign_slot(s, slot, owner, t)
    g = g or guard()
    raw = g if isinstance(g, bytes) else g.encode()
    r = apply_slot_request(s, owner, SLOT_GUARD, body_guard(slot, seq0 + 1, raw), t, **kw)
    assert r.control in (CONTROL_OK,) or raw != g, r
    r = apply_slot_request(s, owner, SLOT_ACTIVATE, body_activate(slot, seq0 + 2, model), t, **kw)
    assert r.control == CONTROL_OK, r
    return s


def point(s, entries=(), t=None, rules=None):
    kw = {} if rules is None else {"rules": rules}
    return slot_epilogue(s, encode_section(list(entries)), t, **kw)


def warm(s, t=None, rules=None):
    """One empty placement point so R_last exists (F6 needs a previous value)."""
    return point(s, (), t, rules)[0]


def entry(s, slot, bids=(), asks=(), model=MODEL_A, withdraw=False, input_position=None, input_time=0,
          output_seq=1, levels=None):
    n = levels if levels is not None else max(len(bids), len(asks))
    bids = tuple(bids) + ((0, 0),) * (n - len(bids))
    asks = tuple(asks) + ((0, 0),) * (n - len(asks))
    pos = s.market.executed if input_position is None else input_position
    return Entry(slot, 1 if withdraw else 0, n, model[:8], pos, input_time, output_seq, bytes([7]) * 32, bids, asks)


def slot_orders(s, slot=None):
    """[(side, price, remaining)] of slot quotes in the book."""
    from slots_model.reference import SLOT_BIT, quote_slot
    out = []
    for (side, price), level in sorted(s.market.book.items()):
        for position, _, remaining in level:
            if position & SLOT_BIT and (slot is None or quote_slot(position) == slot):
                out.append((side, price, remaining))
    return out
