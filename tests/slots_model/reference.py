"""CPU reference of the maker-slot guard layer (deliverable 2 of the maker-slots work).

Specification: the maker-slot guard (tensor/release/docs/worm.md, section 4).

This is a test reference, not a CPU execution path of the chain: nothing in the
chain calls it and it never consumes GPU output. A later GPU guard kernel is
correct only if it produces the same bytes from the same inputs (the vectors in
tests/slots_vectors.json). Plain Python, standard library only; hashing and the
market commitment come from tests/commitment_v2_model.py (the tree's independent
hashlib model of commitment format 2).

What the reference covers: the 32-byte guard vector (version 3), the slot bank and
its record, the node's slot section, the placement point NODE_END_V1 (three passes
from one snapshot), the per-quote guard and the per-slot fail-safes, the three
control requests, outside orders and cancels as far as they meet slot quotes
(`apply_event` of k/tc.cuh, rewritten here), the oracle-import node rule as a hook,
and the commitments: the section hash, the placement record chained into the
market digest, the bank root and the auth-state/v3 root.

Every place where the specification is silent or ambiguous is marked `AMBIGUITY`
with the conservative choice made (a slot in doubt quotes nothing). The owner's
seven questions (spec 2 section 13.4), owner approved 16 November, are the
constants under "Owner answers"; each is one constant or one function.
"""
from __future__ import annotations

import copy
import hashlib
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import commitment_v2_model as cm  # noqa: E402  (tests/commitment_v2_model.py)

# ---- Chain constants (existing, k/tc.cuh) ------------------------------------------
TICKS, ORDERS, ACCOUNTS = cm.TICKS, cm.ORDERS, cm.ACCOUNTS
GROUP = cm.GROUP
BID, ASK = 0, 1
OP_LIMIT, OP_CANCEL = 1, 2
TX_VERSION = 0
STATUS_ACCEPTED, STATUS_REJECTED = 0, 1
# Reason (k/tc.cuh) plus SLOT_QUOTE (spec 1 section 5.4).
OK, BAD_VERSION, BAD_FORMAT, BAD_MARKET, UNKNOWN_OP, BAD_ACCOUNT = 0, 1, 2, 3, 4, 5
BAD_SIDE, BAD_PRICE, BAD_QTY, NOT_FOUND, NOT_OWNER, REMAINDER_DROPPED = 6, 7, 8, 9, 10, 11
ARITHMETIC_OVERFLOW, SLOT_QUOTE = 12, 13
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
U64_MAX = (1 << 64) - 1

# ---- Slot constants [proposal constants of spec 2] ---------------------------------
SLOT_BANK = 256            # slots a market (spec 2 section 4.1)
MAX_LEVELS = 8             # quote levels a side (spec 2 section 2.5)
SLOT_BIT = 1 << 63         # bit 63 of Order::position marks a slot quote (spec 1 section 5.4)
GEN_BITS = 51              # spec 2 section 2.5
POSITION_LAST = (1 << 63) - 1  # with slots on, stream positions stop here (spec 1 section 5.4)
NO_OWNER = 0xFFFFFFFF
NO_MODEL = bytes(32)

GUARD_VERSION = 3
FLAG_ENABLED, FLAG_TIME_UNIT = 0x01, 0x02
REF_MID, REF_ORACLE, REF_LAST_FILL = 1, 2, 3
REF_KINDS = (REF_MID, REF_ORACLE, REF_LAST_FILL)

ENTRY_WITHDRAW = 0x01
ENTRY_HEADER = 2 + 1 + 1 + 8 + 8 + 8 + 8   # 36 bytes (spec 2 section 4.1)

# Slot status (spec 2 section 3.4)
EMPTY, INVALID, DISABLED, NO_MODEL_STATUS, LAPSED, WAITING, LATCHED_JUMP, ACTIVE = range(8)
STATUS_NAMES = ["EMPTY", "INVALID", "DISABLED", "NO_MODEL", "LAPSED", "WAITING", "LATCHED_JUMP", "ACTIVE"]

# Control requests (spec 2 section 7.1) and their results.
SLOT_ACTIVATE, SLOT_GUARD, SLOT_DISABLE = 4, 5, 6
ORACLE_IMPORT = 7  # AMBIGUITY: no kind number exists; a placeholder for the node rule only
BODY_BYTES = 64
CONTROL_OK = 0
SLOT_NOT_OWNER, SLOT_STALE, SLOT_INVALID_PARAMS, SLOT_UNKNOWN, SLOT_ACTIVATION_BOUND = 16, 17, 18, 19, 20
MALFORMED, POSITION_EXHAUSTED = "MALFORMED", "POSITION_EXHAUSTED"  # refusals: no position

# Activation bound (spec 2 section 7.1): "values from deliverable 5". Placeholders,
# named so they can be changed in one place; not measured, not the owner's numbers.
ACTIVATIONS_MAX = 4
ACTIVATION_WINDOW = 64

# ---- Owner answers (spec 2 section 13.4; all seven owner approved 16 November) -------
# Q1: market nodes carry no agreed time yet. Lapse counts decisions; the time path is
#     implemented against an abstract node time `t` and used when node_time is True.
NODE_TIME = False
# Q2: re-guard every resting slot quote at every placement point.
REGUARD_EVERY_POINT = True
# Q3: an oracle import ends its node (see node_requests_valid).
ORACLE_IMPORT_ENDS_NODE = True
# Q4: three references; an absent reference withdraws the slot. The oracle is absent
#     until the oracle work reaches markets, and nothing stands in for it.
ORACLE_AVAILABLE = False
# Q5: max_age is a guard field (offset 20) refusing stale model input (see entry_fresh).
# Q7: output_digest recorded in each section entry, 32 bytes.
OUTPUT_DIGEST_BYTES = 32
# (Q6, how weights reach validators, is outside this layer.)


@dataclass(frozen=True)
class Rules:
    node_time: bool = NODE_TIME
    reguard_every_point: bool = REGUARD_EVERY_POINT
    oracle_import_ends_node: bool = ORACLE_IMPORT_ENDS_NODE
    oracle_available: bool = ORACLE_AVAILABLE
    output_digest_bytes: int = OUTPUT_DIGEST_BYTES
    # Commitment format B (the device's -DTC_FORMAT_B=1;
    # tensor/release/docs/state-commitments.md): no market digest is chained (it
    # stays 32 zero bytes), and each placement point takes a stream position with a
    # b1 record and leaf (see slot_epilogue). apply_trade, apply_oracle_import and
    # encode_state take the same switch as a keyword `fmt_b`. Off: exactly as before.
    fmt_b: bool = False


DEFAULT_RULES = Rules()


def sha(data):
    return hashlib.sha256(data).digest()


domain = cm.domain


class NodeInvalid(Exception):
    """The node fails a structure check: voters refuse the whole node."""


# ---- Guard parameters: the 32-byte vector, version 3 (spec 2 section 3.2) -------------

GUARD_FORMAT = "<BBBBHHIIIIQ"
assert struct.calcsize(GUARD_FORMAT) == 32


@dataclass(frozen=True)
class Guard:
    version: int = GUARD_VERSION
    flags: int = FLAG_ENABLED
    ref: int = REF_MID
    levels_max: int = 1
    band: int = 1
    jump_bound: int = 0
    max_size: int = 1
    position_limit: int = 0
    lapse: int = 1
    max_age: int = 0
    reserved: int = 0

    def encode(self) -> bytes:
        return struct.pack(GUARD_FORMAT, self.version, self.flags, self.ref, self.levels_max, self.band,
                           self.jump_bound, self.max_size, self.position_limit, self.lapse, self.max_age,
                           self.reserved)

    @staticmethod
    def decode(raw: bytes) -> "Guard":
        assert len(raw) == 32
        return Guard(*struct.unpack(GUARD_FORMAT, raw))

    @property
    def enabled(self):
        return bool(self.flags & FLAG_ENABLED)

    @property
    def time_unit(self):
        return 1 if self.flags & FLAG_TIME_UNIT else 0


def guard_valid(raw: bytes, rules: Rules = DEFAULT_RULES) -> bool:
    """Every field in its spec 2 section 3.2 range.

    AMBIGUITY (spec 2 section 3.4 F2): spec 1 checked field ranges only when
    enabled = 1; spec 2 says "guard invalid" without that condition. Here every
    field is checked whether or not the slot is enabled (a disabled slot can be
    disabled with SLOT_DISABLE, which needs no vector)."""
    g = Guard.decode(raw)
    if g.version != GUARD_VERSION:
        return False
    if g.flags & ~(FLAG_ENABLED | FLAG_TIME_UNIT):
        return False
    if g.flags & FLAG_TIME_UNIT and not rules.node_time:
        return False  # "time_unit = 1 is invalid while nodes carry no time"
    if g.ref not in REF_KINDS:
        return False
    if not 1 <= g.levels_max <= MAX_LEVELS:
        return False
    if not 1 <= g.band <= TICKS - 1:
        return False
    if not 0 <= g.jump_bound <= TICKS - 1:
        return False
    if g.max_size < 1:
        return False
    if g.lapse < 1:
        return False
    # position_limit 0..2^32-1 and max_age 0..2^32-1: every u32 is in range.
    return g.reserved == 0


# ---- The slot bank (spec 1 section 9.1 as revised by spec 2 sections 3 and 4.3) --------

QUOTE_RECORD = "<QBBHI"  # id, side, level, price, size: 16 bytes
assert struct.calcsize(QUOTE_RECORD) == 16
QUOTES_MAX = 2 * MAX_LEVELS


@dataclass
class SlotRecord:
    owner: int = NO_OWNER
    guard: bytes = bytes(32)
    model: bytes = NO_MODEL       # the active model hash; zero = none
    seq: int = 0                  # last accepted control request's seq
    d_owner: int = 0              # placement ordinal at which the owner's last request counts (F5)
    t_owner: int = 0              # node time (ms) of the owner's last request; 0 without node time
    status: int = EMPTY
    latched: int = 0              # F7 latch
    capacity: int = 0             # a quote was omitted for want of a free order entry
    generation: int = 0
    act_window: int = 0           # activation bound: the window index counted
    act_count: int = 0
    quotes: list = field(default_factory=list)  # [(id, side, level, price, size)] as placed

    def encode(self) -> bytes:
        assert len(self.quotes) <= QUOTES_MAX
        data = struct.pack("<I", self.owner) + self.guard + self.model
        data += struct.pack("<QQQBBBQQIB", self.seq, self.d_owner, self.t_owner, self.status, self.latched,
                            self.capacity, self.generation, self.act_window, self.act_count, len(self.quotes))
        for q in self.quotes:
            data += struct.pack(QUOTE_RECORD, *q)
        data += bytes(16 * (QUOTES_MAX - len(self.quotes)))
        return data

    @staticmethod
    def decode(raw: bytes) -> "SlotRecord":
        assert len(raw) == SLOT_RECORD_BYTES
        owner, = struct.unpack_from("<I", raw, 0)
        guard, model = raw[4:36], raw[36:68]
        seq, d_owner, t_owner, status, latched, capacity, gen, act_window, act_count, n = \
            struct.unpack_from("<QQQBBBQQIB", raw, 68)
        quotes = [struct.unpack_from(QUOTE_RECORD, raw, SLOT_RECORD_HEAD + 16 * i) for i in range(n)]
        return SlotRecord(owner, guard, model, seq, d_owner, t_owner, status, latched, capacity, gen,
                          act_window, act_count, [tuple(q) for q in quotes])


SLOT_RECORD_HEAD = 4 + 32 + 32 + struct.calcsize("<QQQBBBQQIB")
SLOT_RECORD_BYTES = SLOT_RECORD_HEAD + 16 * QUOTES_MAX
DEFAULT_RECORD = SlotRecord().encode()


@dataclass
class Bank:
    d: int = 0                                   # placement points so far
    last_fill: Optional[int] = None              # spec 2 section 3.1 kind 3, committed here
    r_last: dict = field(default_factory=lambda: {k: None for k in REF_KINDS})
    time_last: int = 0                           # last node time (only with node time)
    slots: list = field(default_factory=lambda: [SlotRecord() for _ in range(SLOT_BANK)])
    # The oracle integration (tensor/release/docs/oracle.md): with oracle_on
    # (the chain built with TC_SETTLEMENT=1) the bank keeps the oracle price as a
    # tick, set by an oracle import, and commits it as its last field. Off: as before.
    oracle: Optional[int] = None
    oracle_on: bool = False

    def fields(self) -> bytes:
        def opt(v):
            return struct.pack("<HB", v or 0, v is not None)
        return (struct.pack("<Q", self.d) + opt(self.last_fill) +
                b"".join(opt(self.r_last[k]) for k in REF_KINDS) + struct.pack("<Q", self.time_last) +
                (opt(self.oracle) if self.oracle_on else b""))


# ---- The market, as far as slots meet it (k/tc.cuh MarketState) -----------------------

@dataclass
class Market:
    market: int = 0
    executed: int = 0
    digest: bytes = field(default_factory=lambda: sha(domain("amoeba/tensor/v0/market-stream") + bytes(4)))
    balances: dict = field(default_factory=dict)   # account -> [net_lots, cash_ticks]
    book: dict = field(default_factory=dict)       # (side, price) -> [[position, account, remaining]] FIFO
    capacity: int = ORDERS                         # order entries (ORDERS on the chain; smaller in tests)

    def live(self):
        return sum(len(v) for v in self.book.values())

    def best(self, side, outside_only=False):
        prices = [p for (s, p), orders in self.book.items() if s == side and orders and
                  (not outside_only or any(not o[0] & SLOT_BIT for o in orders))]
        if not prices:
            return None
        return max(prices) if side == BID else min(prices)


@dataclass
class State:
    market: Market = field(default_factory=Market)
    bank: Bank = field(default_factory=Bank)

    def copy(self) -> "State":
        m, b = self.market, self.bank
        market = Market(m.market, m.executed, m.digest, {a: list(v) for a, v in m.balances.items()},
                        {k: [list(o) for o in v] for k, v in m.book.items()}, m.capacity)
        slots = [copy.copy(r) for r in b.slots]
        for r in slots:
            r.quotes = list(r.quotes)
        return State(market, Bank(b.d, b.last_fill, dict(b.r_last), b.time_last, slots, b.oracle, b.oracle_on))


# ---- Quote ids (spec 2 section 2.5) --------------------------------------------------------

def quote_id(slot, generation, side, level):
    assert 0 <= slot < SLOT_BANK and side in (BID, ASK) and 0 <= level < MAX_LEVELS
    return SLOT_BIT | slot << 55 | (generation % (1 << GEN_BITS)) << 4 | (side * MAX_LEVELS + level)


def quote_slot(order_id):
    return (order_id >> 55) & 0xFF


# ---- The node's slot section (spec 2 section 4) ----------------------------------------------

@dataclass(frozen=True)
class Entry:
    slot: int
    flags: int = 0
    levels: int = 0
    model: bytes = bytes(8)           # first 8 bytes of the model hash
    input_position: int = 0
    input_time: int = 0
    output_seq: int = 0
    output_digest: bytes = bytes(32)
    bids: tuple = ()                  # ((price, size),) * levels; size 0 = none at that level
    asks: tuple = ()

    def encode(self) -> bytes:
        assert len(self.bids) == len(self.asks) == self.levels
        data = struct.pack("<HBB", self.slot, self.flags, self.levels) + self.model
        data += struct.pack("<QQQ", self.input_position, self.input_time, self.output_seq)
        data += self.output_digest
        for price, size in (*self.bids, *self.asks):
            data += struct.pack("<HI", price, size)
        return data

    @property
    def withdraw(self):
        return bool(self.flags & ENTRY_WITHDRAW)


def encode_section(entries) -> bytes:
    return struct.pack("<H", len(entries)) + b"".join(e.encode() for e in entries)


def entry_bytes(levels, rules=DEFAULT_RULES):
    return ENTRY_HEADER + rules.output_digest_bytes + 12 * levels


SECTION_MAX_BYTES = 2 + SLOT_BANK * entry_bytes(MAX_LEVELS)  # 2 + 256 * 164


def decode_section(raw: bytes, parent_position: int, rules: Rules = DEFAULT_RULES):
    """Section bytes to entries, or NodeInvalid (spec 2 section 4.2).

    Structure checks: the encoding parses exactly to its end and fits the bound;
    entries strictly ascending by slot; slot < SLOT_BANK; levels <= MAX_LEVELS;
    input_position <= the parent's position. Added (AMBIGUITY, see report):
    reserved entry flag bits must be zero; input_time must be zero while nodes carry
    no time (spec 4.1 says it is 0 then, but not what a non-zero value means)."""
    if len(raw) > SECTION_MAX_BYTES:
        raise NodeInvalid("section over the bound")
    if len(raw) < 2:
        raise NodeInvalid("section shorter than its count")
    count, = struct.unpack_from("<H", raw, 0)
    if count > SLOT_BANK:
        raise NodeInvalid("more entries than slots")
    at, entries, previous = 2, [], -1
    head = ENTRY_HEADER + rules.output_digest_bytes
    for _ in range(count):
        if at + head > len(raw):
            raise NodeInvalid("entry truncated")
        slot, flags, levels = struct.unpack_from("<HBB", raw, at)
        model = raw[at + 4:at + 12]
        input_position, input_time, output_seq = struct.unpack_from("<QQQ", raw, at + 12)
        digest = raw[at + ENTRY_HEADER:at + head]
        at += head
        if slot >= SLOT_BANK:
            raise NodeInvalid("slot out of range")
        if slot <= previous:
            raise NodeInvalid("entries not strictly ascending")
        previous = slot
        if flags & ~ENTRY_WITHDRAW:
            raise NodeInvalid("reserved entry flags")
        if levels > MAX_LEVELS:
            raise NodeInvalid("levels over MAX_LEVELS")
        if input_position > parent_position:
            raise NodeInvalid("input_position after the parent")
        if not rules.node_time and input_time != 0:
            raise NodeInvalid("input_time while nodes carry no time")
        if at + 12 * levels > len(raw):
            raise NodeInvalid("quotes truncated")
        quotes = [struct.unpack_from("<HI", raw, at + 6 * i) for i in range(2 * levels)]
        at += 12 * levels
        entries.append(Entry(slot, flags, levels, model, input_position, input_time, output_seq, digest,
                             tuple(quotes[:levels]), tuple(quotes[levels:])))
    if at != len(raw):
        raise NodeInvalid("trailing bytes")
    return entries


def section_hash(raw: bytes) -> bytes:
    """Node::slots (spec 2 section 4.3). AMBIGUITY: the spec writes the domain as a
    bare string; the tree's convention (domain(), 32 bytes zero-padded) is used."""
    return sha(domain("amoeba/tensor/slot-section/v1") + raw)


# ---- Reference prices (spec 2 section 3.1) ----------------------------------------------------

def outside_mid(m: Market):
    """floor((xb + xa) / 2) over levels holding at least one order without bit 63."""
    xb, xa = m.best(BID, outside_only=True), m.best(ASK, outside_only=True)
    if xb is None or xa is None:
        return None
    return (xb + xa) // 2


def oracle_reference(state: State, rules: Rules = DEFAULT_RULES):
    """Absent until the oracle import exists (Q4). Nothing stands in for it. With
    rules.oracle_available (the oracle integration): the tick of the market's latest
    oracle import, absent before the first."""
    if rules.oracle_available:
        return state.bank.oracle
    return None


def apply_oracle_import(s: State, row: bytes, tick: int, fmt_b: bool = False):
    """An accepted OP_ORACLE_PRICE row (settle/chain_auth.cuh): it takes a position,
    sets the bank's oracle tick (computed by the caller from the market's terms)
    and joins the stream digest as tc::apply_event forms an event with no fills.
    Only the accepted case is modelled (the row's field and phase rules are the
    chain's; the fixture's imports are all accepted)."""
    m = s.market
    if m.executed >= POSITION_LAST:
        return POSITION_EXHAUSTED
    m.executed += 1
    o = Outcome(m.executed, STATUS_ACCEPTED, OK)
    s.bank.oracle = tick
    if not fmt_b:
        m.digest = sha(m.digest + row + o.head())
    return o


def references(state: State, rules: Rules = DEFAULT_RULES):
    return {REF_MID: outside_mid(state.market), REF_ORACLE: oracle_reference(state, rules),
            REF_LAST_FILL: state.bank.last_fill}


# ---- The guard (spec 2 sections 3.3 and 3.4) --------------------------------------------------

def guard_quotes(candidate, g: Guard, r: int, net_lots: int):
    """Per-quote tests 1 to 4, in order; failing quotes are omitted.

    candidate: [(side, level, price, size)], bids by level then asks by level.
    AMBIGUITY (section 3.3 test 4): an omitted quote does not count toward the
    cumulative position; later quotes on that side are still tested."""
    kept, total = [], {BID: 0, ASK: 0}
    for side, level, price, size in candidate:
        if not level < g.levels_max:                                  # 1
            continue
        if not (0 <= price <= TICKS - 1 and 1 <= size <= g.max_size):  # 2
            continue
        if r is None or abs(price - r) > g.band:                       # 3
            continue
        after = total[side] + size                                     # 4, checked i64
        if side == BID:
            projected = net_lots + after
            if projected > I64_MAX or projected > g.position_limit:
                continue
        else:
            projected = net_lots - after
            if projected < I64_MIN or projected < -g.position_limit:
                continue
        total[side] = after
        kept.append((side, level, price, size))
    return kept


def entry_quotes(e: Entry):
    out = [(BID, k, p, s) for k, (p, s) in enumerate(e.bids) if s]
    return out + [(ASK, k, p, s) for k, (p, s) in enumerate(e.asks) if s]


def resting_quotes(m: Market, rec: SlotRecord):
    """[(side, level, price, remaining)] of the slot's quotes still in the book, in record order."""
    out = []
    for order_id, side, level, price, size in rec.quotes:
        for position, account, remaining in m.book.get((side, price), []):
            if position == order_id:
                out.append((side, level, price, remaining))
                break
        else:
            raise AssertionError("bank record without its order")
    return out


def entry_fresh(e: Entry, g: Guard, parent_position: int, t):
    """F8, the age half: the model's input is not older than max_age (Q5)."""
    if g.time_unit:
        # AMBIGUITY: an input_time after the node's time is treated as stale (ignored).
        return t is not None and e.input_time <= t and t - e.input_time <= g.max_age
    return parent_position - e.input_position <= g.max_age


def lapsed(rec: SlotRecord, g: Guard, d: int, t):
    """F5. In the time unit with node time; otherwise in placement points (decisions)."""
    if g.time_unit:
        return t - rec.t_owner >= g.lapse
    return d - rec.d_owner >= g.lapse


def decide(state: State, slot: int, entry: Optional[Entry], refs, d, t, parent_position, rules):
    """Pass 0 for one slot: (status, want, latch). Fail-safes F1-F9 in table order;
    the first that applies decides."""
    rec, m = state.bank.slots[slot], state.market
    if rec.owner == NO_OWNER:
        return EMPTY, [], False                                         # F1
    if not guard_valid(rec.guard, rules):
        return INVALID, [], False                                       # F2
    g = Guard.decode(rec.guard)
    if not g.enabled:
        return DISABLED, [], False                                      # F3
    if rec.model == NO_MODEL:
        return NO_MODEL_STATUS, [], False                               # F4
    if lapsed(rec, g, d, t):
        return LAPSED, [], False                                        # F5
    r, r_last = refs[g.ref], state.bank.r_last[g.ref]
    if r is None or r_last is None:
        return WAITING, [], False                                       # F6
    if rec.latched or abs(r - r_last) > g.jump_bound:
        return LATCHED_JUMP, [], True                                   # F7
    use = (entry is not None and entry.model == rec.model[:8] and
           entry_fresh(entry, g, parent_position, t))                   # F8
    if use and entry.withdraw:
        return ACTIVE, [], False                                        # F9
    if use:
        candidate = entry_quotes(entry)
    elif rules.reguard_every_point:
        candidate = resting_quotes(m, rec)
    else:
        return ACTIVE, resting_quotes(m, rec), False                    # Q2 = no: resting stand
    net = m.balances.get(rec.owner, [0, 0])[0]
    return ACTIVE, guard_quotes(candidate, g, r, net), False


# ---- Book operations used by placement ---------------------------------------------------------

def unlink(m: Market, side, price, position):
    level = m.book[(side, price)]
    for i, order in enumerate(level):
        if order[0] == position:
            del level[i]
            if not level:
                del m.book[(side, price)]
            return order
    raise AssertionError("order not in its level")


def rest(m: Market, side, price, position, account, qty):
    m.book.setdefault((side, price), []).append([position, account, qty])


# ---- The placement point NODE_END_V1 (spec 2 section 2.2, spec 1 sections 5.2-5.3) --------------

def placement_order():
    """Pass 2's fixed public order: ascending slot number (a lower number wins a cross)."""
    return range(SLOT_BANK)


def placement_record(d, shash, changed):
    """The canonical record chained into MarketState::digest.

    changed: [(slot, generation, status, capacity, cancelled_ids, placed)] with
    placed = [(id, side, level, price, size)], ascending slot. Spec 1 section 9.2
    plus the section hash (spec 2 section 4.3). AMBIGUITY: counts are written
    before each list (the spec names the fields, not the framing)."""
    data = struct.pack("<Q", d) + shash + struct.pack("<H", len(changed))
    for slot, gen, status, capacity, cancelled, placed in changed:
        data += struct.pack("<HQBBB", slot, gen, status, capacity, len(cancelled))
        data += b"".join(struct.pack("<Q", i) for i in cancelled)
        data += struct.pack("<B", len(placed)) + b"".join(struct.pack(QUOTE_RECORD, *q) for q in placed)
    return data


def chain_placement(digest, record):
    return sha(domain("amoeba/tensor/slot-placement/v1") + digest + record)


def placement_record_b(d, shash, statuses, changed):
    """Format B's placement record: v1's record with the status of every slot after
    pass 0 (SLOT_BANK bytes, slot 0 first) between the section hash and the rest."""
    assert len(statuses) == SLOT_BANK
    v1 = placement_record(d, shash, changed)
    return v1[:40] + bytes(statuses) + v1[40:]


def placement_hash_b(record):
    return sha(domain("amoeba/tensor/slot-placement/b1") + record)


@dataclass
class PointResult:
    statuses: list
    changed: list
    record: bytes
    section_hash: bytes
    # Format B only (rules.fmt_b): the point's stream position, record hash and leaf.
    position: Optional[int] = None
    record_hash: Optional[bytes] = None
    leaf: Optional[bytes] = None


def slot_epilogue(state: State, section: bytes, t=None, rules: Rules = DEFAULT_RULES):
    """Apply a node's slot section at its start. Returns (new_state, PointResult);
    raises NodeInvalid (the node is refused, the state is untouched).

    t: the node's agreed time in ms, or None while nodes carry none."""
    if rules.node_time != (t is not None):
        raise ValueError("node time given without node time, or missing with it")
    parent_position = state.market.executed
    entries = {e.slot: e for e in decode_section(section, parent_position, rules)}
    if t is not None and t < state.bank.time_last:
        raise NodeInvalid("node time below the parent's")
    s = state.copy()
    m, bank = s.market, s.bank
    if t is not None:
        bank.time_last = t
    assert bank.d < U64_MAX
    bank.d += 1
    d = bank.d
    refs = references(s, rules)

    # Pass 0: decide every slot against the one snapshot.
    plans = []
    for slot in range(SLOT_BANK):
        rec = bank.slots[slot]
        status, want, latch = decide(s, slot, entries.get(slot), refs, d, t, parent_position, rules)
        resting = resting_quotes(m, rec)
        plans.append((status, want, want != resting))
        rec.status = status
        if latch:
            rec.latched = 1

    # Pass 1: withdraw every resting quote of each slot whose set changes.
    cancelled = {}
    for slot, (_, _, change) in enumerate(plans):
        if change:
            rec = bank.slots[slot]
            cancelled[slot] = [q[0] for q in rec.quotes]
            for order_id, side, _, price, _ in rec.quotes:
                unlink(m, side, price, order_id)
            rec.quotes = []

    # Pass 2: place, ascending slot, bids then asks by level, post-only, capacity.
    changed = []
    for slot in placement_order():
        status, want, change = plans[slot]
        if not change:
            continue
        rec = bank.slots[slot]
        rec.generation += 1
        rec.capacity = 0
        placed = []
        for side, level, price, size in want:
            if m.live() >= m.capacity:
                rec.capacity = 1          # this and the rest of the set are omitted
                break
            best_opposite = m.best(ASK if side == BID else BID)
            if best_opposite is not None and (price >= best_opposite if side == BID else price <= best_opposite):
                continue                  # post-only: would cross the live book
            order_id = quote_id(slot, rec.generation, side, level)
            rest(m, side, price, order_id, rec.owner, size)
            placed.append((order_id, side, level, price, size))
        rec.quotes = placed
        changed.append((slot, rec.generation, status, rec.capacity, cancelled[slot], placed))

    for kind in REF_KINDS:
        if refs[kind] is not None:
            bank.r_last[kind] = refs[kind]
    shash = section_hash(section)
    statuses = [p[0] for p in plans]
    if rules.fmt_b:
        # Format B: the point takes a stream position after its three passes; its
        # leaf (format_b_model.placement_point_leaf) replaces the digest chaining.
        import format_b_model as fb
        if m.executed >= POSITION_LAST:
            raise NodeInvalid("no stream position left for the placement point")  # AMBIGUITY
        m.executed += 1
        record = placement_record_b(d, shash, statuses, changed)
        record_hash = placement_hash_b(record)
        leaf = fb.placement_point_leaf(m.executed, record_hash, len(changed), d)
        return s, PointResult(statuses, changed, record, shash, m.executed, record_hash, leaf)
    record = placement_record(d, shash, changed)
    m.digest = chain_placement(m.digest, record)
    return s, PointResult(statuses, changed, record, shash)


# ---- Outside orders and cancels (apply_event, k/tc.cuh, with the slot changes) -------------

def tx_bytes(op, side, price, qty, account, market=0, target=0, version=TX_VERSION, flags=0):
    return struct.pack("<BBBBIIIIIQQQQQ", version, op, side, flags, market, account, price, qty, 0, 0,
                       target, 0, 0, 0)


@dataclass
class Outcome:
    position: int
    status: int
    reason: int
    fills: int = 0
    filled: int = 0
    rested: int = 0
    notional: int = 0

    def head(self):
        return struct.pack("<QBBBBIIIQ", self.position, self.status, self.reason, 0, 0, self.fills,
                           self.filled, self.rested, self.notional)


def validate(m: Market, tx):
    version, op, side, flags, market, account, price, qty, pad, _, target, r0, r1, r2 = \
        struct.unpack("<BBBBIIIIIQQQQQ", tx)
    if version != TX_VERSION:
        return BAD_VERSION
    if flags or pad or r0 or r1 or r2:
        return BAD_FORMAT
    if market != m.market:
        return BAD_MARKET
    if op not in (OP_LIMIT, OP_CANCEL):
        return UNKNOWN_OP
    if account >= ACCOUNTS:
        return BAD_ACCOUNT
    if side > ASK:
        return BAD_SIDE
    if price >= TICKS:
        return BAD_PRICE
    if op == OP_LIMIT and qty == 0:
        return BAD_QTY
    return OK


def _do_limit(s: State, tx, o: Outcome, fills: list):
    m = s.market
    _, _, side, _, _, account, limit, qty, *_ = struct.unpack("<BBBBIIIIIQQQQQ", tx)
    trial = {a: list(v) for a, v in m.balances.items()}        # preflight: an overflow rejects the whole event
    remaining, opp = qty, side ^ 1
    walk = []
    prices = sorted({p for (sd, p) in m.book if sd == opp}, reverse=(opp == BID))
    for price in prices:
        if remaining == 0 or (price > limit if side == BID else price < limit):
            break
        for order in m.book[(opp, price)]:
            if remaining == 0:
                break
            take = min(remaining, order[2])
            if order[1] != account:
                lots = take if side == BID else -take
                for who, dl, dc in ((account, lots, -lots * price), (order[1], -lots, lots * price)):
                    b = trial.setdefault(who, [0, 0])
                    b[0] += dl
                    b[1] += dc
                    if not (I64_MIN <= b[0] <= I64_MAX and I64_MIN <= b[1] <= I64_MAX):
                        return ARITHMETIC_OVERFLOW
            walk.append((price, order[0], order[1], take))
            remaining -= take
    for price, position, maker, take in walk:
        level = m.book[(opp, price)]
        order = level[0]
        assert order[0] == position
        fills.append(struct.pack("<QIIII", position, maker, price, take, 0))
        if maker != account:
            lots = take if side == BID else -take
            for who, dl, dc in ((account, lots, -lots * price), (maker, -lots, lots * price)):
                b = m.balances.setdefault(who, [0, 0])
                b[0] += dl
                b[1] += dc
        order[2] -= take
        o.fills += 1
        o.filled += take
        o.notional += take * price
        s.bank.last_fill = price           # spec 2 section 3.1: last_fill, per fill
        if order[2] == 0:
            unlink(m, opp, price, position)
            if position & SLOT_BIT:        # keep the bank's records one to one with the book
                rec = s.bank.slots[quote_slot(position)]
                rec.quotes = [q for q in rec.quotes if q[0] != position]
    for b in [k for k, v in m.balances.items() if v == [0, 0]]:
        del m.balances[b]
    left = qty - o.filled
    if left == 0:
        return OK
    if m.live() >= m.capacity:
        o.reason = REMAINDER_DROPPED
        return OK
    rest(m, side, limit, m.executed, account, left)
    o.rested = left
    return OK


def _do_cancel(s: State, tx, o: Outcome):
    m = s.market
    _, _, side, _, _, account, price, _, _, _, target, *_ = struct.unpack("<BBBBIIIIIQQQQQ", tx)
    if target & SLOT_BIT:
        return SLOT_QUOTE     # spec 1 section 5.4: refused before any search
    for order in m.book.get((side, price), []):
        if order[0] == target:
            if order[1] != account:
                return NOT_OWNER
            o.rested = order[2]
            unlink(m, side, price, target)
            return OK
    return NOT_FOUND


def apply_trade(s: State, tx: bytes, fmt_b: bool = False):
    """One outside event, mutating s. Returns its Outcome, or POSITION_EXHAUSTED.
    fmt_b: format B, no digest chained."""
    m = s.market
    if m.executed >= POSITION_LAST:
        return POSITION_EXHAUSTED
    m.executed += 1
    o = Outcome(m.executed, STATUS_ACCEPTED, OK)
    fills = []
    reason = validate(m, tx)
    if reason == OK:
        reason = _do_limit(s, tx, o, fills) if tx[1] == OP_LIMIT else _do_cancel(s, tx, o)
    if reason != OK:
        o.status, o.reason = STATUS_REJECTED, reason
    if not fmt_b:
        m.digest = sha(m.digest + tx + b"".join(fills) + o.head())
    return o


# ---- Control requests (spec 2 section 7.1, spec 1 section 8) ------------------------------------

def body_activate(slot, seq, model, pull=False):
    return struct.pack("<HHIQ", slot, 0, 0, seq) + model + struct.pack("<B", 1 if pull else 0) + bytes(15)


def body_guard(slot, seq, guard_raw):
    return struct.pack("<HHIQ", slot, 0, 0, seq) + guard_raw + bytes(16)


def body_disable(slot, seq):
    return struct.pack("<HHIQ", slot, 0, 0, seq) + bytes(48)


def parse_body(kind, body):
    """Body layouts [AMBIGUITY: spec 2 gives the fields, not offsets; spec 1 section 8's
    layout is kept]: slot u16 @0, reserved u16 @2, reserved u32 @4, seq u64 @8, then
    ACTIVATE: model hash @16, flags u8 @48 (bit 0 pull), reserved @49..63;
    GUARD: vector @16, reserved @48..63; DISABLE: reserved @16..63.
    Any non-zero reserved byte, unknown flag bit or a zero model hash: MALFORMED."""
    if kind not in (SLOT_ACTIVATE, SLOT_GUARD, SLOT_DISABLE) or len(body) != BODY_BYTES:
        return None
    slot, r0, r1, seq = struct.unpack_from("<HHIQ", body, 0)
    if r0 or r1:
        return None
    if kind == SLOT_ACTIVATE:
        model, flags = body[16:48], body[48]
        if flags & ~1 or any(body[49:]) or model == NO_MODEL:
            return None
        return slot, seq, model, bool(flags & 1)
    if kind == SLOT_GUARD:
        if any(body[48:]):
            return None
        return slot, seq, body[16:48], None
    if any(body[16:]):
        return None
    return slot, seq, None, None


def pull(s: State, slot):
    """Cancel every resting quote of a slot at the request's own position."""
    rec = s.bank.slots[slot]
    ids, lots = [], 0
    for order_id, side, _, price, _ in rec.quotes:
        lots += unlink(s.market, side, price, order_id)[2]
        ids.append(order_id)
    rec.quotes = []
    return ids, lots


def chain_request(digest, position, account, kind, control, body, pulled):
    """AMBIGUITY: no spec gives the digest record of a slot request. This one binds
    the position, signer, kind, result, body and the ids pulled, so a pull changes
    the stream digest (Kept trees rely on that, k/commitment/market.cuh)."""
    return sha(domain("amoeba/tensor/slot-request/v1") + digest +
               struct.pack("<QIII", position, account, kind, control) + body +
               struct.pack("<B", len(pulled)) + b"".join(struct.pack("<Q", i) for i in pulled))


@dataclass
class ControlOutcome:
    position: int
    control: int
    pulled: list
    lots: int


def apply_slot_request(s: State, account, kind, body, t=None, rules: Rules = DEFAULT_RULES):
    """One session-signed slot request after admission (signature, nonce, session:
    the existing auth path, not modelled). Mutates s. Returns ControlOutcome, or
    MALFORMED / POSITION_EXHAUSTED (refusals: no position, nothing changes)."""
    if rules.node_time != (t is not None):
        raise ValueError("node time given without node time, or missing with it")
    parsed = parse_body(kind, body)
    if parsed is None:
        return MALFORMED
    m, bank = s.market, s.bank
    if m.executed >= POSITION_LAST:
        return POSITION_EXHAUSTED
    m.executed += 1
    slot, seq, payload, pull_flag = parsed
    control, pulled, lots = CONTROL_OK, [], 0
    if slot >= SLOT_BANK:
        control = SLOT_UNKNOWN
    elif bank.slots[slot].owner != account:
        control = SLOT_NOT_OWNER        # an unassigned slot too
    elif seq <= bank.slots[slot].seq:
        control = SLOT_STALE
    else:
        rec = bank.slots[slot]
        if kind == SLOT_ACTIVATE:
            window = (bank.d + 1) // ACTIVATION_WINDOW   # the point at which it takes effect
            count = rec.act_count if rec.act_window == window else 0
            if count >= ACTIVATIONS_MAX:
                control = SLOT_ACTIVATION_BOUND
        if control == CONTROL_OK:
            rec.seq = seq
            rec.d_owner = bank.d + 1      # F5: counts from the next placement point
            rec.t_owner = t if t is not None else 0
            if kind == SLOT_ACTIVATE:
                rec.act_window, rec.act_count = window, count + 1
                rec.model = payload
                rec.latched = 0
                if pull_flag:
                    pulled, lots = pull(s, slot)
            elif kind == SLOT_GUARD:
                rec.guard = payload
                rec.latched = 0
                if not guard_valid(payload, rules):
                    control = SLOT_INVALID_PARAMS
                    rec.status = INVALID
                    pulled, lots = pull(s, slot)
                elif not Guard.decode(payload).enabled:
                    rec.status = DISABLED
                    pulled, lots = pull(s, slot)
            else:
                # AMBIGUITY: SLOT_DISABLE clears the guard's enabled bit, so an
                # enabling SLOT_GUARD (F3's "clears by") is what re-enables.
                rec.guard = bytes([rec.guard[0], rec.guard[1] & ~FLAG_ENABLED]) + rec.guard[2:]
                rec.status = DISABLED
                pulled, lots = pull(s, slot)
    if not rules.fmt_b:
        m.digest = chain_request(m.digest, m.executed, account, kind, control, body, pulled)
    return ControlOutcome(m.executed, control, pulled, lots)


def assign_slot(s: State, slot, owner, t=None):
    """Test-only assignment (the brief: "for testing, assign slots directly")."""
    assert 0 <= owner < ACCOUNTS
    rec = s.bank.slots[slot]
    assert rec.owner == NO_OWNER and not rec.quotes
    rec.owner = owner
    rec.d_owner = s.bank.d + 1
    rec.t_owner = t or 0


# ---- The oracle-import node rule (spec 2 section 2.3, Q3) --------------------------------------

def node_requests_valid(kinds, rules: Rules = DEFAULT_RULES):
    """An oracle import ends its node: voters refuse a node in which an import is
    followed by another request."""
    if rules.oracle_import_ends_node:
        for i, kind in enumerate(kinds):
            if kind == ORACLE_IMPORT and i != len(kinds) - 1:
                return False
    return True


def execute_node(state: State, section: bytes, requests, t=None, rules: Rules = DEFAULT_RULES):
    """A node: its epilogue at its start, then its requests in order.
    requests: [("trade", tx)] | [("slot", account, kind, body)] | [("oracle", row, tick)].
    Raises NodeInvalid for a malformed section or an import not at the end."""
    kinds = [ORACLE_IMPORT if r[0] == "oracle" else 0 for r in requests]
    if not node_requests_valid(kinds, rules):
        raise NodeInvalid("an oracle import must end its node")
    s, point = slot_epilogue(state, section, t, rules)
    results = []
    for r in requests:
        if r[0] == "trade":
            results.append(apply_trade(s, r[1], rules.fmt_b))
        elif r[0] == "slot":
            results.append(apply_slot_request(s, r[1], r[2], r[3], t, rules))
        else:
            # ("oracle", row, tick): the oracle integration's import (needs oracle_available).
            if not rules.oracle_available or len(r) != 3:
                raise NotImplementedError("an oracle import needs Rules(oracle_available=True) and a row")
            results.append(apply_oracle_import(s, r[1], r[2], rules.fmt_b))
    return s, point, results


# ---- Book structure with slot quotes (spec 1 section 5.4) ---------------------------------------

def valid_book_structure(s: State):
    """Outside orders keep strictly increasing positions <= executed along a level;
    slot orders are skipped by that test and must match the bank's records one to
    one (id, side, price, owner as account, 1 <= remaining <= size)."""
    m = s.market
    records = {}
    for slot, rec in enumerate(s.bank.slots):
        for order_id, side, level, price, size in rec.quotes:
            if order_id in records or quote_slot(order_id) != slot or not order_id & SLOT_BIT:
                return False
            if order_id & 0xF != side * MAX_LEVELS + level:
                return False
            records[order_id] = (side, price, rec.owner, size)
    seen = set()
    if m.live() > m.capacity:
        return False
    for (side, price), level in m.book.items():
        if not level or side not in (BID, ASK) or not 0 <= price < TICKS:
            return False
        last = 0
        for position, account, remaining in level:
            if remaining < 1:
                return False
            if position & SLOT_BIT:
                want = records.get(position)
                if want is None or want[:3] != (side, price, account) or remaining > want[3] or position in seen:
                    return False
                seen.add(position)
            else:
                if position <= last or position > m.executed:
                    return False
                last = position
    if seen != set(records):
        return False
    bb, ba = m.best(BID), m.best(ASK)
    return bb is None or ba is None or bb < ba


# ---- Commitments (spec 1 section 9.2, spec 2 section 4.3) ----------------------------------------

def bank_root(bank: Bank) -> bytes:
    leaves = []
    for group in range(SLOT_BANK // GROUP):
        data = domain("amoeba/tensor/slot-leaf/v1") + struct.pack("<I", group)
        for rec in bank.slots[group * GROUP:(group + 1) * GROUP]:
            data += rec.encode()
        leaves.append(sha(data))
    return sha(domain("amoeba/tensor/slot-bank/v1") + struct.pack("<II", SLOT_BANK, GROUP) +
               bank.fields() + cm.tree_hash(leaves))


def market_root(m: Market) -> bytes:
    balances = {a: tuple(v) for a, v in m.balances.items()}
    book = {k: [tuple(o) for o in v] for k, v in m.book.items()}
    return cm.market_root(m.market, m.executed, m.digest, balances, book)


def market_root_b(m: Market) -> bytes:
    """Format B's market root (market-state/b1: format 2's fields without the digest)."""
    import format_b_model as fb
    balances = {a: tuple(v) for a, v in m.balances.items()}
    book = {k: [tuple(o) for o in v] for k, v in m.book.items()}
    return fb.market_root_b(m.market, m.executed, balances, book)


def state_root_v3(genesis, market_hash, authority_hash, history, bank_hash):
    """auth-state/v3: format 2's root with the bank root as a fourth input (switch on only)."""
    return sha(domain("amoeba/tensor/auth-state/v3") + genesis + market_hash + authority_hash + history +
               bank_hash)


# ---- Canonical state bytes (for the vectors) -----------------------------------------------------

def encode_state(s: State, fmt_b: bool = False) -> bytes:
    """market u32, executed u64, digest, capacity u32; balances (count u32, then
    account u32, net_lots i64, cash_ticks i64 ascending); levels (count u32, then
    side u8, price u16, count u32 and orders {position u64, account u32, remaining u32}
    in FIFO order, ascending side then price); bank fields; assigned records (count
    u16, then slot u16 and the record) for every record that is not the default.
    fmt_b: the digest field is 32 zero bytes (format B keeps no market digest)."""
    m, bank = s.market, s.bank
    data = struct.pack("<IQ", m.market, m.executed) + (bytes(32) if fmt_b else m.digest) + struct.pack("<I", m.capacity)
    data += struct.pack("<I", len(m.balances))
    for a in sorted(m.balances):
        data += struct.pack("<Iqq", a, *m.balances[a])
    data += struct.pack("<I", len(m.book))
    for side, price in sorted(m.book):
        level = m.book[(side, price)]
        data += struct.pack("<BHI", side, price, len(level))
        data += b"".join(struct.pack("<QII", *o) for o in level)
    data += bank.fields()
    records = [(i, r.encode()) for i, r in enumerate(bank.slots) if r.encode() != DEFAULT_RECORD]
    data += struct.pack("<H", len(records))
    for i, raw in records:
        data += struct.pack("<H", i) + raw
    return data


def decode_state(raw: bytes, oracle_on: bool = False) -> State:
    s = State()
    s.bank.oracle_on = oracle_on
    m, bank = s.market, s.bank
    m.market, m.executed = struct.unpack_from("<IQ", raw, 0)
    m.digest = raw[12:44]
    m.capacity, = struct.unpack_from("<I", raw, 44)
    at = 48
    n, = struct.unpack_from("<I", raw, at)
    at += 4
    for _ in range(n):
        a, lots, cash = struct.unpack_from("<Iqq", raw, at)
        m.balances[a] = [lots, cash]
        at += 20
    n, = struct.unpack_from("<I", raw, at)
    at += 4
    for _ in range(n):
        side, price, count = struct.unpack_from("<BHI", raw, at)
        at += 7
        m.book[(side, price)] = [list(struct.unpack_from("<QII", raw, at + 16 * i)) for i in range(count)]
        at += 16 * count
    bank.d, = struct.unpack_from("<Q", raw, at)
    at += 8
    v, present = struct.unpack_from("<HB", raw, at)
    bank.last_fill = v if present else None
    at += 3
    for k in REF_KINDS:
        v, present = struct.unpack_from("<HB", raw, at)
        bank.r_last[k] = v if present else None
        at += 3
    bank.time_last, = struct.unpack_from("<Q", raw, at)
    at += 8
    if oracle_on:
        v, present = struct.unpack_from("<HB", raw, at)
        bank.oracle = v if present else None
        at += 3
    n, = struct.unpack_from("<H", raw, at)
    at += 2
    for _ in range(n):
        i, = struct.unpack_from("<H", raw, at)
        bank.slots[i] = SlotRecord.decode(raw[at + 2:at + 2 + SLOT_RECORD_BYTES])
        at += 2 + SLOT_RECORD_BYTES
    assert at == len(raw)
    return s
