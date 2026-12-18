"""The unified engine's term words on the host (the unified contract section 14, "the
term's words"; slice U4, host side). Written from that section, not from the card's code
(pinned/sink/tests/core_b_unified.cuh): traffic/unified_term_check.py compares the card's host build against this file.

Plain Python (struct, hashlib), as spot_state.py: the driver (cb_live_term_openings.py, the term end's readback, the
checkpoints), the gateway (service.py and its readers) and the stand-in chain (service/fake_chain.py) all import it.
service_state.py hands an export whose first word is EXPORT_MARK here, so every reader of an export (read_export,
export_verdict, recovery_verdict, parse, first_word_difference, opening_hash_of_export) takes a unified chain's too.

The state (`UState`): the engine's `executed` (the chain's position, 14.1), the faucet flag, the rows (each
[usdc, amba, usdc_received, usdc_sent, amba_received, amba_sent], usdc and amba signed), the directory in listing order
(unified_commitment_model.Entry: a live entry names its Section, a retired one keeps its final root) and the slot of
each entry. A Section is unified_commitment_model.Section: its 30 header words (14.4), its book
{(side, tick): [(position, account, remaining)]} in FIFO order and its positions {account: (net_lots, range)}.

- 14.2, the opening economics (`economics`): [UNIFECO1, R, faucet, D, S], R rows x 6, D directory entries x 8, each live
  section in directory order (its header, a futures section's R net_lots and R range words, its orders x 4 in book
  order), then the carried part (cb_live_term_openings.carried_opening: T, chain id, E, L = 0, cursors, sessions, the
  bridge recipients' block when any).
- 14.3, the export (`export_market`, `export_words`, `parse`): [UNIFMKT1, executed, live orders, ok, total_usdc,
  total_amba, test_faucet, D, S, W], A rows x 6, the directory, each live section with A net_lots and A range words a
  futures section, then the authority words (service_state.authority_words) and six zero record words.
- 14.5, the opening digest (`opening_digest`): every block always present; the next term's opening is the export's
  state as it stands (no roll: grid rolls are in-term ROLL imports).
- 14.6, the background checkpoint's block (`CHECKPOINT_LAYOUT`, words 96..159 after UNIFCKP1) and the snapshot's
  market words laid out of it (`snapshot_market_words`).
- 14.7, the import ring rows (`ring_row`, `import_request`, `import_body`).
- The engine root (contract 13) through unified_commitment_model.py (`engine_view`).
- The spot house (contract 21.6, a TC_UNIFIED_SPOT_HOUSE engine: `spot_house()`, the bundle's
  TC_TERM_UNIFIED_SPOT_HOUSE=1): every section's header is 35 words, the house's five (target, ref, ref_n, ref_t,
  frozen; a futures section's zero) after the ranges' (`HOUSE`), a spot section may hold its house (credit owner) and
  line, and the checkpoint layout names the five fields' offsets at words 160-164 (`HOUSE_LAYOUT`). A Section's `house`
  carries them (unified_commitment_model hashes them only when it is set). A raw checkpoint is checked in the form its
  own layout names (`checkpoint_house`, `house_form`), not the process's switch.

With the engine's worm (TC_UNIFIED_WORM_VM with TC_WORM_VM; docs/worm.md 6.8, stage 3): once
the bank is open the export ends, after the record words, with the bank's v2 section (worm_vm_section.py: the futures
form, its words units, 0, 10,000), as a TC_WORM_VM futures market's does; `parse` checks it against the section it is
bound to (a live spot section, its index positions at most that section's count: the sink's worm_uni_install) and
gives it as `worm_vm` (hex), the next opening carries it after the sessions (cb_live_term_openings.carried_opening) and
the opening digest binds it last (worm_vm_section.opening_binding: term_end.cuh's worm_uni_opening). Never opened:
nothing, and every word is as before.

The manifest's `unified` entry (genesis.opening_of; JSON): the AMBA columns (`amba`, `ambaReceived`, `ambaSent`; the
USDC columns are the opening's `collateral`, `received` and `sent`, as a spot opening's quote), `directory`
[{market, kind, state, slot, root (hex, a retired entry's)}] and `sections` [{the header by name, `positions`
{account: [net, range]}, `orders` [[side, tick, position, account, remaining]] in book order}], plus `symbols`
{market id: symbol} (the gateway's names; not hashed).
"""
import contextlib
import contextvars
import hashlib
import os
import struct
from dataclasses import dataclass, field

import unified_commitment_model as UC

ECON_MARK = int.from_bytes(b'UNIFECO1', 'little')     # 0x314f434546494e55
EXPORT_MARK = int.from_bytes(b'UNIFMKT1', 'little')   # 0x31544b4d46494e55
CHECKPOINT_MARK = int.from_bytes(b'UNIFCKP1', 'little')   # 0x31504b4346494e55
FORMAT_UNIFIED = 'amoeba-service-state/unified1'
ECON_HEAD_WORDS, EXPORT_HEAD_WORDS, SECTION_WORDS, ROW_WORDS, DIR_WORDS, ORDER_WORDS = 5, 10, 30, 6, 8, 4
RECORD_WORDS = 6                       # the six zero words where a single market's record went (14.3)
CREDIT_NONE = 0xFFFFFFFF
FUTURES, SPOT = 0, 1
LIVE, RETIRED = UC.LIVE, UC.RETIRED
PHASE_OPEN, PHASE_CLOSED, PHASE_FINAL = 0, 1, 2
TICKS, T = 1024, 1023
TOTAL_MAX = 1 << 62
M64 = (1 << 64) - 1
SECTIONS_DEFAULT, DIRECTORY_DEFAULT = 8, 256    # TC_UNIFIED_SECTIONS, TC_UNIFIED_DIRECTORY (contract 1.3)
OPENING_DOMAIN = b'amoeba/dev-service/opening/u1'.ljust(32, b'\0')
USDC, AMBA = 0, 1                     # an asset: a cash op's side, a row's index
ROW_FIELDS = ('usdc', 'amba', 'usdc_received', 'usdc_sent', 'amba_received', 'amba_sent')
# 14.4, the section header's 30 words, by name (the manifest's keys and the difference messages).
HEADER = ('market', 'kind', 'executed', 'live', 'product', 'expiry', 'w0', 'w1', 'w2', 'roll_lots_lo', 'roll_lots_hi',
          'roll_ticks_lo', 'roll_ticks_hi', 'rolls', 'phase', 'source', 'n', 'value', 'k', 's', 'credit_owner',
          'credit_limit', 'short_d', 'short_r', 'oracle_in', 'oracle_out', 'ed', 'eu', 'sigma', 'spread_bps')
assert len(HEADER) == SECTION_WORDS
# Contract 21.6 (TC_UNIFIED_SPOT_HOUSE): the house's five header words after the ranges', by name.
HOUSE = ('target', 'ref', 'ref_n', 'ref_t', 'frozen')
HOUSE_ZERO = (0, 0, 0, 0, 0)


# A checkpoint's engine form while the host lays it out and checks its root (house_form): this thread's, over the
# process's switch. None: the switch decides.
_HOUSE_FORM = contextvars.ContextVar('unified_spot_house_form', default=None)


def spot_house():
    """Whether the chain's engine has the spot house (contract 21, TC_UNIFIED_SPOT_HOUSE): the bundle profile's
    TC_TERM_UNIFIED_SPOT_HOUSE=1, which service.py passes on as it passes the engine's sizes; inside house_form, the
    form it names."""
    form = _HOUSE_FORM.get()
    if form is not None:
        return form
    return os.environ.get('TC_TERM_UNIFIED_SPOT_HOUSE') == '1'


def checkpoint_house(layout):
    """The engine form a raw checkpoint's own layout (its meta's `layout`) names: True when it names the spot house's
    five offsets (HOUSE_LAYOUT: a TC_UNIFIED_SPOT_HOUSE sink's layout kernel writes them at words 160-164, and its
    driver refuses a house layout without them, checkpoint_layout), False when it names none, None for a layout that
    is not a unified one. The card's state root hashes the five words in every section header exactly when its build
    has the house, so the host lays the checkpoint out and hashes it in this form (house_form), whatever this process's
    switch says: a tool run without the switch (checkpoint_check.py) checks a house chain's checkpoint as the card
    certified it. ValueError for a layout naming only some of the five, or for one without them in a process whose
    switch says the chain has the house (its bundle is not the build that wrote it)."""
    if not isinstance(layout, dict) or not any(name in layout for name in CHECKPOINT_LAYOUT):
        return None
    named = [name for name in HOUSE_LAYOUT if name in layout]
    if named and len(named) != len(HOUSE_LAYOUT):
        raise ValueError(f'a unified checkpoint layout naming {len(named)} of the spot house\'s five offsets '
                         '(contract 21.6): all of them or none')
    if not named and os.environ.get('TC_TERM_UNIFIED_SPOT_HOUSE') == '1':
        raise ValueError('a unified checkpoint without the spot house\'s offsets (contract 21.6), on a chain whose '
                         'bundle has the house (TC_TERM_UNIFIED_SPOT_HOUSE=1): another build wrote it')
    return bool(named)


@contextlib.contextmanager
def house_form(house):
    """spot_house() answers `house` (True or False) in this thread for the block's duration; None leaves the switch."""
    token = _HOUSE_FORM.set(bool(house)) if house is not None else None
    try:
        yield
    finally:
        if token is not None:
            _HOUSE_FORM.reset(token)


def header_count():
    """A section header's words: 30 (14.4), 35 with the spot house (contract 21.6)."""
    return SECTION_WORDS + (len(HOUSE) if spot_house() else 0)


def house_of(sec):
    """A section's five house words (zero when it carries none)."""
    return tuple(int(x) for x in sec.house) if sec.house is not None else HOUSE_ZERO
EXPORT_HEAD = ('mark', 'executed', 'live orders', 'ok', 'total_usdc', 'total_amba', 'test_faucet', 'directory',
               'sections', 'market words')
# 14.7: the ring row's import ops.
OP_CLOSE, OP_SETTLE, OP_ORACLE_PRICE, OP_CREDIT, OP_ORACLE_OUT, OP_HOUSE_REVENUE = 3, 4, 5, 7, 8, 9
OP_LIST, OP_RETIRE, OP_ROLL = 20, 21, 22
# Contract 21.3 (a TC_UNIFIED_SPOT_HOUSE engine): the spot house's line and target; a chain without the switch refuses
# both (its card does not parse them).
OP_HOUSE_LINE, OP_HOUSE_TARGET = 40, 41
IMPORT_OPS = (OP_CLOSE, OP_SETTLE, OP_ORACLE_PRICE, OP_CREDIT, OP_ORACLE_OUT, OP_HOUSE_REVENUE, OP_LIST, OP_RETIRE,
              OP_ROLL, OP_HOUSE_LINE, OP_HOUSE_TARGET)
RING_ROW_BYTES = 64


def u64(v):
    return int(v) & M64


def signed(v):
    v = int(v)
    return v - (1 << 64) if v >> 63 else v


def is_unified(raw):
    """Whether `raw` (bytes) is a unified chain's export (14.3: EXPORT_MARK first)."""
    return len(raw) >= 8 and struct.unpack_from('<Q', raw)[0] == EXPORT_MARK


def export_words_max(accounts, directory=DIRECTORY_DEFAULT, sections=SECTIONS_DEFAULT, orders=4096, future_slots=None):
    """The book readback's most words (14.9, EXPORT_WORDS_MAX as contract 18 has it): 10 + 6A + 8 DIRECTORY +
    SECTIONS (30 + 4 ORDERS) + FUTURE_SLOTS x 2A (only a futures section carries position words; the futures slots
    default to one a section, TC_UNIFIED_FUTURE_SLOTS)."""
    future_slots = sections if future_slots is None else future_slots
    return EXPORT_HEAD_WORDS + ROW_WORDS * accounts + DIR_WORDS * directory + sections * (
        header_count() + ORDER_WORDS * orders) + future_slots * 2 * accounts


@dataclass
class UState:
    """A unified engine's state as the term's words carry it (module docstring)."""
    executed: int
    faucet: int
    rows: list
    directory: list = field(default_factory=list)   # [UC.Entry]
    slots: list = field(default_factory=list)       # each entry's slot (a retired one's last: ruling R1)

    @property
    def total_usdc(self):
        return sum(int(r[USDC]) for r in self.rows)

    @property
    def total_amba(self):
        return sum(int(r[AMBA]) for r in self.rows)

    def live(self):
        """[(entry index, entry, slot)] of the live entries, in directory order."""
        return [(i, e, self.slots[i]) for i, e in enumerate(self.directory) if e.state == LIVE]

    def section(self, market):
        """The live section with this market id, or None."""
        return next((e.section for _, e, _ in self.live() if e.market == market), None)

    def orders(self):
        return sum(e.section.live for _, e, _ in self.live())

    def engine(self, sizes):
        """unified_commitment_model.Engine of this state at `sizes` (the rows padded to its accounts; with the spot
        house every live section carries its house words, zero when it had none)."""
        if spot_house():
            for _, e, _ in self.live():
                if e.section.house is None:
                    e.section.house = HOUSE_ZERO
        rows = [tuple(int(x) for x in r) for r in self.rows[:sizes.accounts]]
        rows += [(0, 0, 0, 0, 0, 0)] * (sizes.accounts - len(rows))
        return UC.Engine(executed=int(self.executed), total_usdc=self.total_usdc, total_amba=self.total_amba,
                         faucet=int(self.faucet), rows=rows, directory=list(self.directory), sizes=sizes)


def engine_view(state, sizes, form):
    """The engine's commitment (contract 13) of `state` at `sizes` in form 'u1' or 'u2': a unified_commitment_model.View
    (its `root`, `accounts`, `sections_root` and the proofs). A section whose book is not sound has no root (14.8):
    check_books first."""
    return UC.View(form, state.engine(sizes))


# ---- the words of one section (14.4) and its book -----------------------------------------------------------------
def header_words(sec):
    """14.4: a section's 30 header words (`live` its book's count); with the spot house its five after them."""
    return [sec.market, sec.kind, sec.executed, sec.live, sec.product, sec.expiry, *[int(w) for w in sec.words],
            sec.roll_lots & M64, sec.roll_lots >> 64, sec.roll_ticks & M64, sec.roll_ticks >> 64, sec.rolls,
            sec.phase, sec.source, sec.n, sec.value, sec.k, sec.s,
            sec.credit_owner, sec.credit_limit, sec.short_d, sec.short_r, sec.oracle_in, sec.oracle_out,
            sec.ed, sec.eu, sec.sigma, sec.spread_bps] + (list(house_of(sec)) if spot_house() else [])


def section_of_header(w):
    """A Section of 14.4's 30 words, or 35 with the house's (its book and positions empty); `live` is checked against
    the book later."""
    w = [int(x) for x in w]
    return UC.Section(market=w[0], kind=w[1], executed=w[2], product=w[4], expiry=w[5], words=tuple(w[6:9]),
                      roll_lots=w[9] | w[10] << 64, roll_ticks=w[11] | w[12] << 64, rolls=w[13], phase=w[14],
                      source=w[15], n=w[16], value=w[17], k=w[18], s=w[19], credit_owner=w[20], credit_limit=w[21],
                      short_d=w[22], short_r=w[23], oracle_in=w[24], oracle_out=w[25], ed=w[26], eu=w[27], sigma=w[28],
                      spread_bps=w[29], house=tuple(w[30:35]) if len(w) > SECTION_WORDS else None)


def book_order(sec):
    """[(side, tick, position, account, remaining)] in book order: bids then asks, ticks ascending, FIFO a level."""
    return [(side, tick, *o) for side, tick in sorted(sec.book) for o in sec.book[(side, tick)]]


def book_words(sec):
    out = []
    for side, tick, position, account, remaining in book_order(sec):
        out += [side * 1024 + tick, position, account, remaining]
    return out


def position_words(sec, count):
    """A futures section's `count` net_lots words (two's complement) and `count` range words (14.2, 14.3)."""
    pos = sec.positions
    return ([u64(pos.get(a, (0, 0))[0]) for a in range(count)] + [int(pos.get(a, (0, 0))[1]) for a in range(count)])


def row_words(row):
    return [u64(v) for v in row]


def dir_words(entry, slot):
    root = (entry.final or bytes(32)) if entry.state == RETIRED else bytes(32)
    return [entry.market, entry.kind, entry.state, slot, *struct.unpack('<4Q', root)]


def section_words(sec, count):
    """A live section's words: its header, a futures section's `count` positions (net, then range), its orders."""
    return header_words(sec) + (position_words(sec, count) if sec.kind == FUTURES else []) + book_words(sec)


# ---- 14.2: the opening economics ------------------------------------------------------------------------------------
def engine_economics(state, roots):
    """14.2's engine part: the head, R rows, the directory, each live section (R positions a futures one)."""
    live = state.live()
    words = [ECON_MARK, roots, int(state.faucet), len(state.directory), len(live)]
    for a in range(roots):
        words += row_words(state.rows[a] if a < len(state.rows) else (0,) * 6)
    for i, e in enumerate(state.directory):
        words += dir_words(e, state.slots[i])
    for _, e, _ in live:
        words += section_words(e.section, roots)
    return words


def economics(state, roots, carried):
    """14.2 whole: the engine part, then `carried` (the carried part's words, its count T first:
    cb_live_term_openings.carried_opening's)."""
    return engine_economics(state, roots) + list(carried)


# ---- 14.3: the export -----------------------------------------------------------------------------------------------
def export_market(state, accounts, ok=1):
    """14.3's header and market words of `state` at the card's `accounts` rows (rows R..A-1 zero)."""
    body = []
    for a in range(accounts):
        body += row_words(state.rows[a] if a < len(state.rows) else (0,) * 6)
    for i, e in enumerate(state.directory):
        body += dir_words(e, state.slots[i])
    live = state.live()
    for _, e, _ in live:
        body += section_words(e.section, accounts)
    head = [EXPORT_MARK, int(state.executed), state.orders(), ok, u64(state.total_usdc), u64(state.total_amba),
            int(state.faucet), len(state.directory), len(live), EXPORT_HEAD_WORDS + len(body)]
    return head + body


def export_words(state, accounts, authority):
    """The whole export: the market words, then `authority` (service_state.authority_words with no record, credit,
    oracle or transfer: its six zero record words last)."""
    return export_market(state, accounts) + list(authority)


def parse_market(words, accounts, roots=None):
    """(UState, W) of an export's market words (14.3), checked: the mark, W within the words, the directory's form,
    each section block at its live entry, book order, the totals, rows R..A-1 (and positions there) zero when `roots`
    is given. Raises ValueError."""
    w = [int(x) for x in words]
    if len(w) < EXPORT_HEAD_WORDS or w[0] != EXPORT_MARK:
        raise ValueError('not a unified chain\'s export')
    _, executed, orders, ok, total_usdc, total_amba, faucet, d, s, size = w[:EXPORT_HEAD_WORDS]
    if size > len(w) or size < EXPORT_HEAD_WORDS + ROW_WORDS * accounts + DIR_WORDS * d:
        raise ValueError('a unified export\'s market words do not fit its length')
    at = EXPORT_HEAD_WORDS
    rows = []
    for a in range(accounts):
        r = w[at + ROW_WORDS * a:at + ROW_WORDS * (a + 1)]
        rows.append([signed(r[0]), signed(r[1]), *r[2:]])
    at += ROW_WORDS * accounts
    directory, slots = [], []
    for i in range(d):
        market, kind, state, slot, *root = w[at:at + DIR_WORDS]
        at += DIR_WORDS
        if not market or kind > SPOT or state not in (LIVE, RETIRED) or any(e.market == market for e in directory):
            raise ValueError(f'directory entry {i} is not one a chain holds: market {market}, kind {kind}, '
                             f'state {state}')
        if state == RETIRED:
            directory.append(UC.Entry(market, kind, RETIRED, final=struct.pack('<4Q', *root)))
        elif any(root):
            raise ValueError(f'directory entry {i} is live with a root')
        else:
            directory.append(UC.Entry(market, kind, LIVE))
        slots.append(slot)
    live = [i for i, e in enumerate(directory) if e.state == LIVE]
    if len(live) != s:
        raise ValueError(f'a unified export of {s} sections whose directory holds {len(live)} live entries')
    if len({slots[i] for i in live}) != len(live):
        raise ValueError('two live sections on one slot')
    width = header_count()
    for i in live:
        if size < at + width:
            raise ValueError('a unified export shorter than its sections')
        sec = section_of_header(w[at:at + width])
        count = w[at + 3]
        at += width
        if sec.market != directory[i].market or sec.kind != directory[i].kind:
            raise ValueError(f'section {sec.market} is not its directory entry\'s ({directory[i].market})')
        if sec.kind == FUTURES:
            if size < at + 2 * accounts:
                raise ValueError('a unified export shorter than its positions')
            nets, ranges = w[at:at + accounts], w[at + accounts:at + 2 * accounts]
            sec.positions = {a: (signed(nets[a]), ranges[a]) for a in range(accounts) if nets[a] or ranges[a]}
            at += 2 * accounts
        if size < at + ORDER_WORDS * count:
            raise ValueError('a unified export shorter than its books')
        last = None
        for j in range(count):
            key, position, account, remaining = w[at:at + ORDER_WORDS]
            at += ORDER_WORDS
            side, tick = key // 1024, key % 1024
            if side > 1 or (last is not None and (side, tick, position) <= last):
                raise ValueError(f'section {sec.market}: its orders are not in book order')
            last = (side, tick, position)
            sec.book.setdefault((side, tick), []).append((position, account, remaining))
        directory[i].section = sec
    if at != size:
        raise ValueError(f'a unified export\'s market words end at {at}, its W says {size}')
    state = UState(executed=executed, faucet=faucet, rows=rows, directory=directory, slots=slots)
    if state.orders() != orders:
        raise ValueError(f'a unified export of {orders} live orders whose books hold {state.orders()}')
    if u64(state.total_usdc) != total_usdc or u64(state.total_amba) != total_amba or \
            not (0 <= state.total_usdc <= TOTAL_MAX and 0 <= state.total_amba <= TOTAL_MAX):
        raise ValueError('a unified export\'s rows do not sum to its totals')
    if not ok:
        raise ValueError('the card did not confirm its export (ok word 0)')
    if roots is not None:
        if any(any(r) for r in rows[roots:]):
            raise ValueError('the chain state has an account beyond the genesis roots')
        for _, e, _ in state.live():
            if any(a >= roots for a in e.section.positions):
                raise ValueError(f'section {e.market} holds a position beyond the genesis roots')
    return state, size


def worm_section_check(section, state):
    """The engine bank's v2 section (bytes) checked against the unified state it ends the export (or opening) of, as the
    sink's worm_uni_install checks it at an opening: worm_vm_section.decode with the market it names, which must be a
    live spot section of `state`, its ownership index's positions at most that section's count, the words a unified
    bank carries (no oracle position, margin 10,000). Returns the decoded section; ValueError (worm_vm_section.Refused
    with the installer's reason) otherwise."""
    import worm_vm_section as WV
    section = bytes(section)
    market = struct.unpack_from('<I', section, 24)[0] if len(section) >= 28 else 0
    entry = next((e for _, e, _ in state.live() if e.market == market), None) if market else None
    if entry is None or entry.kind != SPOT:
        raise WV.Refused(5, f'the bank names market {market}, no live spot section of this chain')
    d = WV.decode(section, market=market, executed=entry.section.executed)
    if d['words']['mark_n'] or d['words']['margin_bps'] != 10000:
        raise WV.Refused(13, 'a unified bank carries no oracle position and margin 10,000')
    return d


def parse(raw, accounts, roots, market=None, group=None):
    """A unified export's bytes as a dict: unified True, `state` (UState: rows A of them), executed, total_usdc,
    total_amba (also `total`), faucet, rows (the R roots' six words), and the authority as service_state.parse gives it
    (cursors, sessions, opened, opened_root, settlement None, and changed, root_slh, opened_init, deprecated when
    present). The record words must be zero and nothing may follow them (no credit line, oracle totals or transfer
    section: refused under TC_UNIFIED) but, with the engine's worm (stage 3), the open bank's v2 section, last: checked
    (worm_section_check) and given as `worm_vm` (hex)."""
    import service_state as SS
    if not is_unified(raw) or len(raw) % 8:
        raise ValueError('not a unified chain\'s export')
    w = struct.unpack(f'<{len(raw) // 8}Q', raw)
    state, size = parse_market(w, accounts, roots)
    # The authority, read by service_state.parse over a futures-shaped stand-in of the market words (the same tail).
    shaped = struct.pack(f'<{4 + 4 * accounts}Q', state.executed, 0, 0, 1, *([0] * 4 * accounts)) + raw[8 * size:]
    out = SS.parse(shaped, accounts, roots)
    if out.get('settlement') is not None or 'credit_owner' in out or 'oracle' in out or 'transferSection' in out:
        raise ValueError('a unified export carries no record, credit line, oracle totals or transfers (its sections hold '
                         'them)')
    if 'worm_vm' in out:                      # the engine's bank, open (stage 3): bound to one of its spot sections
        worm_section_check(bytes.fromhex(out['worm_vm']), state)
    out.update(unified=True, state=state, executed=state.executed, total_usdc=state.total_usdc,
               total_amba=state.total_amba, total=state.total_usdc, faucet=state.faucet, rows=state.rows[:roots],
               resting=[])
    return out


def export_header(role, genesis, market, accounts, raw, last_row):
    """service_state.export_header of a unified export (FORMAT_UNIFIED): the words checked (parse) and described."""
    if not is_unified(raw) or len(raw) % 8:
        raise ValueError('not a unified chain\'s export')
    w = struct.unpack(f'<{len(raw) // 8}Q', raw)
    _, size = parse_market(w, accounts)
    if len(w) < size + 2:
        raise ValueError('a unified export shorter than its authority')
    roots, sessions = w[size], w[size + 1]
    state = parse(raw, accounts, roots, market)
    vm_fields = {}
    if state.get('worm_vm'):                  # the engine's bank (stage 3), as service_state.export_header names one
        import worm_vm_section as WV
        d = WV.decode(bytes.fromhex(state['worm_vm']))
        vm_fields = dict(wormVm=dict(head=d['head'].hex(), bytes=d['bytes'], worms=len(d['parsed']['worms']),
                                     active=WV.active_count(d['parsed']), market=d['parsed']['market']))
    return dict(format=FORMAT_UNIFIED, validator=role, genesis=genesis, market=market, accounts=accounts,
                live=state['state'].orders(), roots=roots, sessions=sessions, words=len(raw) // 8,
                sha256=hashlib.sha256(raw).hexdigest(), market_sha256=hashlib.sha256(raw[:8 * size]).hexdigest(),
                position=last_row['ordered'], node=last_row['node'], state_root=last_row['state_root'],
                sections=len(state['state'].live()), directory=len(state['state'].directory), **vm_fields)


def first_difference(a, b, accounts):
    """Where two unified exports first differ, in words a person reads."""
    import service_state as SS
    wa, wb = struct.unpack(f'<{len(a) // 8}Q', a), struct.unpack(f'<{len(b) // 8}Q', b)
    size = wa[9] if len(wa) > 9 else 0
    for i in range(min(size, max(len(wa), len(wb)))):
        x, y = (wa[i] if i < len(wa) else None), (wb[i] if i < len(wb) else None)
        if x == y:
            continue
        if i < EXPORT_HEAD_WORDS:
            return f'{EXPORT_HEAD[i]} {x} != {y}'
        if i < EXPORT_HEAD_WORDS + ROW_WORDS * accounts:
            account, name = divmod(i - EXPORT_HEAD_WORDS, ROW_WORDS)
            return f'account {account} {ROW_FIELDS[name]} {x} != {y}'
        return f'market word {i} {x} != {y} (the directory or a section)'
    shaped = [struct.pack(f'<{4 + 4 * accounts}Q', w[1], 0, 0, 1, *([0] * 4 * accounts)) + r[8 * (w[9] if len(w) > 9 else 0):]
              for w, r in ((wa, a), (wb, b))]
    return SS.first_word_difference(*shaped, accounts)


# ---- 14.5: the opening digest ---------------------------------------------------------------------------------------
def opening_digest(state, roots, chain, cursors, sessions, recipients=None, deprecated=0, worm_vm=None):
    """14.5 (bytes): H(domain, R, the chain field (32 bytes: zeros for a chain's first term), E, faucet u8, R rows, D and
    the directory, S and each live section (header, a futures section's R net and R range words, its orders), R
    cursors, C and the sessions, B and the bridge recipients, the deprecated set u32). `cursors`: sparse
    {account: [next, exhausted, revoked]}; `sessions`: session dicts (service_state.session_of's); `recipients`:
    {account: hex} (today's rule for which accounts have one: service_state.carried_bridge_recipients). `worm_vm`: the
    engine bank's carried v2 section (bytes or hex; stage 3), bound last as term_end.cuh's worm_uni_opening binds it
    (worm_vm_section.opening_binding with this chain field); none: nothing, as before."""
    import service_state as SS
    h = hashlib.sha256()

    def q(v):
        h.update(struct.pack('<Q', u64(v)))
    h.update(OPENING_DOMAIN)
    q(roots)
    h.update(bytes(chain) if chain else bytes(32))
    q(state.executed)
    h.update(bytes([1 if state.faucet else 0]))
    for a in range(roots):
        for v in row_words(state.rows[a] if a < len(state.rows) else (0,) * 6):
            q(v)
    q(len(state.directory))
    for i, e in enumerate(state.directory):
        q(e.market), q(e.kind), q(e.state), q(state.slots[i])
        h.update((e.final or bytes(32)) if e.state == RETIRED else bytes(32))
    live = state.live()
    q(len(live))
    for _, e, _ in live:
        for v in section_words(e.section, roots):
            q(v)
    rows = [(0, 0, 0)] * roots
    for account, row in (cursors or {}).items():
        rows[int(account)] = tuple(row)
    for row in rows:
        for v in row:
            q(v)
    q(len(sessions or ()))
    for v in sessions or ():
        for x in (SS.session_word0(v), v['id'], v['granted_at']):
            q(x)
        h.update(bytes.fromhex(v['key']))
        q(v['top']), q(v['used'])
    items = sorted(((int(a), bytes.fromhex(r)) for a, r in (recipients or {}).items()), key=lambda x: x[0])
    q(len(items))
    for a, who in items:
        q(a)
        h.update(who)
    h.update(struct.pack('<I', int(deprecated or 0)))
    if worm_vm:
        import worm_vm_section as WV
        section = bytes.fromhex(worm_vm) if isinstance(worm_vm, str) else bytes(worm_vm)
        h.update(WV.opening_binding(section, bytes(chain) if chain else bytes(32)))
    return h.digest()


def opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients=None, deprecated=None):
    """service_state.opening_hash_of_export for a unified export: the digest of the opening the next term takes from
    it, which is the export's state as it stands (14.5: no roll), with the chain id it names, the faucet flag it keeps,
    the carried bridge recipients and the deprecated set the statements sign (the export's when None)."""
    out = parse(raw, accounts, roots)
    state = out['state']
    state = UState(state.executed, int(bool(test_faucet)), state.rows[:roots], state.directory, state.slots)
    deprecated = int(out.get('deprecated') or 0) if deprecated is None else int(deprecated)
    return opening_digest(state, roots, chain, out['cursors'], out['sessions'], bridge_recipients or {}, deprecated,
                          out.get('worm_vm'))


# ---- the 14.2 checks on the host (what the card's opening refuses, with its reason) ---------------------------------
class OpeningRefused(ValueError):
    """An opening 14.2 refuses; `reason` is the card's (open_engine's, contract 14.9): 20 the head, 21 a row, 22 the
    directory, 23 a section header, 24 a section's positions or book, 25 the totals or a free below zero, 26 the
    faucet flag against the genesis."""

    def __init__(self, reason, what):
        super().__init__(f'{what} (the card\'s opening refuses it: {reason})')
        self.reason = reason


def spot_grid_valid(lo, step, lot):
    """tc/market.cuh spot_grid_valid (spot_state.grid_valid)."""
    return step >= 1 and 1 <= lot <= TOTAL_MAX and 0 <= lo <= TOTAL_MAX and step <= (TOTAL_MAX - lo) // T


def section_req(sec, account):
    """(USDC, AMBA) the account holds back in the section (contract 1.4), recounted from its book."""
    b = sb = a_ = sa = 0
    for (side, tick), q in sec.book.items():
        for _, owner, remaining in q:
            if owner == account:
                if side == 0:
                    b += remaining
                    sb += remaining * tick
                else:
                    a_ += remaining
                    sa += remaining * tick
    if sec.kind == SPOT:
        lo, step, lot = sec.words
        return b * lo + sb * step, a_ * lot
    n = sec.positions.get(account, (0, 0))[0]
    bid_gain = T * min(b, max(0, -n)) - sb
    ask_gain = sa - T * max(0, a_ - max(0, n))
    return sec.words[2] * (T * max(0, -n) + max(0, -bid_gain, -ask_gain)), 0


def check_header(sec, entry, roots, owners):
    """14.2's rules on one live section's header words (reason 23)."""
    def no(what):
        raise OpeningRefused(23, f'section {sec.market}: {what}')
    if sec.market != entry.market or sec.kind != entry.kind:
        no(f'not its directory entry\'s ({entry.market}, kind {entry.kind})')
    if sec.ed or sec.eu or sec.sigma or sec.spread_bps:
        no('a ranges word (U1r)')
    record = (sec.n, sec.value, sec.k, sec.s, sec.source)
    house = house_of(sec)
    if sec.kind == SPOT and spot_house():
        # Contract 21: a spot section may hold its house (the credit owner) and its line; no record, short or oracle
        # words; its target and sample within 2^62, the breaker 0 or 1.
        if not spot_grid_valid(*sec.words):
            no(f'a grid no spot section holds: {sec.words}')
        if sec.phase or any(record) or sec.short_d or sec.short_r or sec.oracle_in or sec.oracle_out:
            no('a spot section holds no record, short or oracle words')
        if house[0] > TOTAL_MAX or house[1] > TOTAL_MAX or house[4] > 1:
            no(f'house words no spot section holds: {house}')
        owner = sec.credit_owner
        if owner != CREDIT_NONE and (owner >= roots or owner in owners):
            no('a house beyond the roots, or the owner of another section')
        if owner == CREDIT_NONE and sec.credit_limit:
            no('a line with no house')
        if owner != CREDIT_NONE:
            owners.add(owner)
        return
    if sec.kind == SPOT:
        if not spot_grid_valid(*sec.words):
            no(f'a grid no spot section holds: {sec.words}')
        if sec.phase or any(record) or sec.credit_owner != CREDIT_NONE or sec.credit_limit or sec.short_d or \
                sec.short_r or sec.oracle_in or sec.oracle_out:
            no('a spot section holds no record, credit owner, line or oracle words')
        return
    if any(house):
        no('house words on a futures section (contract 21.5)')
    _, vpt, k = sec.words
    if not vpt or not 1 <= k <= 1 << 32:
        no('futures terms: value_per_tick > 0, 1 <= k <= 2^32')
    if sec.roll_lots or sec.roll_ticks or sec.rolls:
        no('a roll input on a futures section')
    if sec.phase > PHASE_FINAL or sec.source > 1:
        no(f'phase {sec.phase}, source {sec.source}')
    if sec.phase == PHASE_OPEN and any(record):
        no('an Open section with a record')
    if sec.phase == PHASE_CLOSED and any(record[1:]):
        no('a Closed section records n alone')
    if sec.phase == PHASE_FINAL and sec.k != k:
        no('a Final record\'s k is not the section\'s')
    owner, final = sec.credit_owner, sec.phase == PHASE_FINAL
    if owner != CREDIT_NONE and (owner >= roots or owner in owners):
        no('a credit owner beyond the roots, or the owner of another section')
    if (owner == CREDIT_NONE and (sec.credit_limit or sec.short_d or sec.short_r)) or (final and sec.credit_limit) or \
            (sec.short_d and not (final and sec.short_d <= sec.short_r)) or (sec.short_r and not sec.short_d):
        no('credit words a section does not hold')
    if sec.oracle_out > sec.oracle_in:
        no('more paid out of the oracle than came in')
    if owner != CREDIT_NONE:
        owners.add(owner)


def check_book(sec, roots, orders):
    """14.2's rules on one live section's positions and orders (reason 24)."""
    def no(what):
        raise OpeningRefused(24, f'section {sec.market}: {what}')
    if any(rng for _, rng in sec.positions.values()):
        no('a range word (U1r)')
    if sec.kind == SPOT and any(n for n, _ in sec.positions.values()):
        no('a spot position')
    if any(a >= roots for a in sec.positions):
        no('a position beyond the roots')
    if sec.kind == FUTURES and sum(n for n, _ in sec.positions.values()):
        no('positions that do not sum to zero')
    if sec.kind == FUTURES and sec.phase == PHASE_FINAL and any(n for n, _ in sec.positions.values()):
        no('a Final section with a position')
    if sec.live > orders or (sec.live and sec.kind == FUTURES and sec.phase != PHASE_OPEN):
        no('more orders than its book holds, or orders in a closed section')
    positions = set()
    for (side, tick), q in sec.book.items():
        if side > 1 or not 0 <= tick < TICKS:
            no('an order off the book')
        last = 0
        for position, account, remaining in q:
            if not 0 < position <= sec.executed or account >= roots or not 0 < remaining < 1 << 32 or \
                    position <= last or position in positions:
                no(f'an order out of form (position {position}, account {account}, remaining {remaining})')
            last = position
            positions.add(position)
    bids = [t for (s, t), q in sec.book.items() if s == 0 and q]
    asks = [t for (s, t), q in sec.book.items() if s == 1 and q]
    if bids and asks and max(bids) >= min(asks):
        no('a crossed book')


def check(state, roots, sections=SECTIONS_DEFAULT, directory=DIRECTORY_DEFAULT, orders=4096, future_slots=None):
    """14.2's opening checks on the host, in its order, over a whole state (an opening a gateway is about to hand the
    card). Raises OpeningRefused with the card's reason; returns `state`."""
    if len(state.rows) < roots or any(any(r) for r in state.rows[roots:]):
        raise OpeningRefused(21, 'the rows are one a root')
    for a, r in enumerate(state.rows[:roots]):
        if r[USDC] < 0 or r[AMBA] < 0 or any(not 0 <= v <= M64 for v in r[2:]):
            raise OpeningRefused(21, f'account {a}\'s row is not one a chain holds')
    if len(state.directory) > directory or len(state.live()) > sections or len(state.slots) != len(state.directory):
        raise OpeningRefused(20, 'the directory or the sections are past the engine\'s')
    check_directory(state.directory, state.slots, sections)
    owners = set()
    futures = 0
    for _, e, _ in state.live():
        if e.section is None:
            raise OpeningRefused(23, f'live entry {e.market} has no section')
        futures += e.section.kind == FUTURES
        if futures > (sections if future_slots is None else future_slots):
            raise OpeningRefused(23, f'more futures sections than the engine\'s futures slots (contract 18)')
        check_header(e.section, e, roots, owners)
        check_book(e.section, roots, orders)
    check_frees(state, roots)
    return state


def check_directory(entries, slots, sections):
    """14.2's rules on the directory (reason 22)."""
    seen, taken = set(), set()
    for i, e in enumerate(entries):
        root = e.final if e.state == RETIRED else None
        if not 0 < e.market <= 0xFFFFFFFF or e.market in seen or e.kind > SPOT or e.state not in (LIVE, RETIRED) or \
                slots[i] >= sections:
            raise OpeningRefused(22, f'directory entry {i} is not one a chain holds')
        seen.add(e.market)
        if e.state == LIVE:
            if slots[i] in taken:
                raise OpeningRefused(22, f'two live entries on slot {slots[i]}')
            taken.add(slots[i])
        elif root is None or len(root) != 32:
            raise OpeningRefused(22, f'retired entry {i} has no final root')


def check_frees(state, roots):
    """The totals at most 2^62 and every account's frees at least zero (reason 25)."""
    if state.total_usdc > TOTAL_MAX or state.total_amba > TOTAL_MAX:
        raise OpeningRefused(25, 'a total past 2^62')
    live = [e.section for _, e, _ in state.live()]
    holders = {a for sec in live for q in sec.book.values() for _, a, _ in q} | \
              {a for sec in live for a, (n, _) in sec.positions.items() if n}
    for a in sorted(holders):
        need = [0, 0]
        for sec in live:
            u, m = section_req(sec, a)
            need[0] += u
            need[1] += m
        if state.rows[a][USDC] < need[0] or state.rows[a][AMBA] < need[1]:
            raise OpeningRefused(25, f'account {a}\'s free is below zero')


def parse_economics(words, roots, genesis_faucet, sections=SECTIONS_DEFAULT, directory=DIRECTORY_DEFAULT,
                    orders=4096, faucet_build=True, future_slots=None):
    """(UState, the words it took) of 14.2's engine part, as the card's opening reads and checks it (open_engine);
    the carried part after it is not read here. Raises OpeningRefused with the card's reason."""
    w = [int(x) for x in words]
    if len(w) < ECON_HEAD_WORDS:
        raise OpeningRefused(20, 'the economics are shorter than their head')
    mark, r, faucet, d, s = w[:ECON_HEAD_WORDS]
    if mark != ECON_MARK or r != roots or faucet > 1 or (faucet and not faucet_build) or d > directory or s > sections:
        raise OpeningRefused(20, f'the head [{mark:#x}, R {r}, faucet {faucet}, D {d}, S {s}] is not this engine\'s')
    if faucet != int(bool(genesis_faucet)):
        raise OpeningRefused(26, 'the faucet flag is not the genesis\'s')
    at = ECON_HEAD_WORDS
    need = at + ROW_WORDS * roots + DIR_WORDS * d
    if len(w) < need:
        raise OpeningRefused(20, 'the economics are shorter than their rows and directory')
    rows = []
    for a in range(roots):
        row = w[at:at + ROW_WORDS]
        at += ROW_WORDS
        if row[0] >> 63 or row[1] >> 63:
            raise OpeningRefused(21, f'account {a}\'s row is below zero')
        rows.append(list(row))
    entries, slots = [], []
    for i in range(d):
        market, kind, state, slot, *root = w[at:at + DIR_WORDS]
        at += DIR_WORDS
        if state == LIVE and any(root):
            raise OpeningRefused(22, f'live directory entry {i} with a root')
        entry = UC.Entry(market, kind, state, final=struct.pack('<4Q', *root) if state == RETIRED else None)
        entries.append(entry)
        slots.append(slot)
    check_directory(entries, slots, sections)
    if sum(e.state == LIVE for e in entries) != s:
        raise OpeningRefused(22, f'S {s} is not the directory\'s live entries')
    owners = set()
    futures = 0
    for i, e in enumerate(entries):
        if e.state != LIVE:
            continue
        width = header_count()
        if len(w) < at + width:
            raise OpeningRefused(23, 'the economics are shorter than their sections')
        sec = section_of_header(w[at:at + width])
        if sec.house is not None and sec.house[4] > 1:
            raise OpeningRefused(23, f'section {sec.market}: the breaker is 0 or 1')
        count = w[at + 3]
        at += width
        check_header(sec, e, roots, owners)
        futures += sec.kind == FUTURES
        if futures > (sections if future_slots is None else future_slots):
            raise OpeningRefused(23, 'more futures sections than the engine\'s futures slots (contract 18)')
        if sec.kind == FUTURES:
            if len(w) < at + 2 * roots:
                raise OpeningRefused(24, 'the economics are shorter than a section\'s positions')
            nets, ranges = w[at:at + roots], w[at + roots:at + 2 * roots]
            at += 2 * roots
            sec.positions = {a: (signed(nets[a]), ranges[a]) for a in range(roots) if nets[a] or ranges[a]}
        if count > orders or len(w) < at + ORDER_WORDS * count:
            raise OpeningRefused(24, f'section {sec.market}: {count} orders')
        last = None
        for _ in range(count):
            key, position, account, remaining = w[at:at + ORDER_WORDS]
            at += ORDER_WORDS
            side, tick = key // 1024, key % 1024
            if side > 1 or (last is not None and (side, tick, position) <= last):
                raise OpeningRefused(24, f'section {sec.market}: an order out of book order')
            last = (side, tick, position)
            sec.book.setdefault((side, tick), []).append((position, account, remaining))
        check_book(sec, roots, orders)
        e.section = sec
    state = UState(executed=0, faucet=faucet, rows=rows, directory=entries, slots=slots)
    check_frees(state, roots)
    return state, at


# ---- the manifest's `unified` entry ---------------------------------------------------------------------------------
JSON_HEADER = dict(market='market', kind='kind', executed='executed', product='product', expiry='expiry',
                   rolls='rolls', phase='phase', source='source', n='n', value='value', k='k', s='s',
                   credit_owner='creditOwner', credit_limit='creditLimit', short_d='shortD', short_r='shortR',
                   oracle_in='oracleIn', oracle_out='oracleOut', ed='ed', eu='eu', sigma='sigma',
                   spread_bps='spreadBps')


def section_json(sec):
    out = {key: int(getattr(sec, name)) for name, key in JSON_HEADER.items()}
    out.update(words=[int(w) for w in sec.words], rollLots=int(sec.roll_lots), rollTicks=int(sec.roll_ticks),
               positions={str(a): [int(n), int(r)] for a, (n, r) in sorted(sec.positions.items()) if n or r},
               orders=[list(o) for o in book_order(sec)])
    if sec.house is not None:
        out['house'] = list(house_of(sec))          # contract 21.6: target, ref, ref_n, ref_t, frozen
    return out


def section_of_json(d):
    sec = UC.Section(**{name: int(d[key]) for name, key in JSON_HEADER.items()}, words=tuple(int(w) for w in d['words']),
                     roll_lots=int(d.get('rollLots') or 0), roll_ticks=int(d.get('rollTicks') or 0),
                     house=tuple(int(x) for x in d['house']) if d.get('house') is not None else
                     (HOUSE_ZERO if spot_house() else None))
    sec.positions = {int(a): (int(n), int(r)) for a, (n, r) in (d.get('positions') or {}).items()}
    for side, tick, position, account, remaining in d.get('orders') or ():
        sec.book.setdefault((int(side), int(tick)), []).append((int(position), int(account), int(remaining)))
    return sec


def opening_entry(state, roots, symbols=None):
    """The manifest fields of `state` (genesis.opening_of's): collateral, received and sent (the USDC columns), and
    `unified` (the AMBA columns, the directory, the live sections, the symbols)."""
    rows = [list(state.rows[a]) if a < len(state.rows) else [0] * 6 for a in range(roots)]
    directory = [dict(market=e.market, kind=e.kind, state=e.state, slot=state.slots[i],
                      root=e.final.hex() if e.state == RETIRED else None) for i, e in enumerate(state.directory)]
    return dict(collateral=[int(r[USDC]) for r in rows], received=[int(r[2]) for r in rows],
                sent=[int(r[3]) for r in rows], net=[0] * roots,
                unified=dict(amba=[int(r[AMBA]) for r in rows], ambaReceived=[int(r[4]) for r in rows],
                             ambaSent=[int(r[5]) for r in rows], directory=directory,
                             sections=[section_json(e.section) for _, e, _ in state.live()],
                             symbols={str(k): v for k, v in (symbols or {}).items()}))


def state_of_opening(m):
    """The UState a manifest (or opening) opens: its rows from the USDC columns and the `unified` entry, its
    directory and live sections, `executed` its position, its faucet flag."""
    u = m['unified']
    roots = len(m['collateral'])
    zeros = [0] * roots
    received, sent = m.get('received') or zeros, m.get('sent') or zeros
    rows = [[int(m['collateral'][a]), int(u['amba'][a]), int(received[a]), int(sent[a]), int(u['ambaReceived'][a]),
             int(u['ambaSent'][a])] for a in range(roots)]
    sections = [section_of_json(s) for s in u.get('sections') or ()]
    directory, slots = [], []
    for d in u.get('directory') or ():
        if int(d['state']) == RETIRED:
            directory.append(UC.Entry(int(d['market']), int(d['kind']), RETIRED, final=bytes.fromhex(d['root'])))
        else:
            sec = next((s for s in sections if s.market == int(d['market'])), None)
            if sec is None:
                raise ValueError(f'the opening\'s live entry {d["market"]} has no section')
            directory.append(UC.Entry(int(d['market']), int(d['kind']), LIVE, sec))
        slots.append(int(d['slot']))
    if len(sections) != sum(e.state == LIVE for e in directory):
        raise ValueError('the opening\'s sections are not its live entries')
    return UState(executed=int(m.get('executed') or 0), faucet=int(bool(m.get('test_faucet'))), rows=rows,
                  directory=directory, slots=slots)


def spot_section(market, grid, product=0, expiry=0):
    """A chain's first-term spot section (14.2, step A): its LIST fields, executed 0, no orders, record, roll input,
    credit or oracle words; credit owner CREDIT_NONE."""
    lo, step, lot = (int(x) for x in grid)
    if not spot_grid_valid(lo, step, lot):
        raise ValueError(f'no spot section holds the grid {grid}')
    return UC.Section(market=int(market), kind=SPOT, executed=0, product=int(product), expiry=int(expiry),
                      words=(lo, step, lot), house=HOUSE_ZERO if spot_house() else None)


def first_state(roots, sections=(), allocation=0, faucet=False):
    """A unified chain's first opening (14.2): `allocation` USDC a root (0 on a backed chain), the sections given
    (step A: one spot section, spot_section) each live on the next slot, or none."""
    rows = [[int(allocation), 0, 0, 0, 0, 0] for _ in range(roots)]
    directory = [UC.Entry(s.market, s.kind, LIVE, s) for s in sections]
    return UState(executed=0, faucet=int(bool(faucet)), rows=rows, directory=directory, slots=list(range(len(sections))))


def manifest_digest(m, roots=None):
    """14.5's digest of a manifest's opening (genesis.opening_hash): its state, chain (hex; none for a chain's first
    term), cursors, sessions, bridge recipients and deprecated set."""
    state = state_of_opening(m)
    roots = len(m['collateral']) if roots is None else roots
    chain = bytes.fromhex(m['chain']) if m.get('chain') else bytes(32)
    return opening_digest(state, roots, chain, m.get('cursors'), m.get('sessions'), m.get('bridge_recipients'),
                          int(m.get('deprecated') or 0), m.get('worm_vm'))


def next_opening(parsed, symbols=None):
    """The economic fields of the opening the next term takes from a parsed export (parse): the state as it stands
    (no roll, 14.5), with its cursors and sessions, and the engine's open worm bank (`worm_vm`, stage 3) when it has
    one."""
    state = parsed['state']
    roots = len(parsed['rows'])
    fields = opening_entry(state, roots, symbols)
    fields.update(resting=[], executed=state.executed, cursors=parsed['cursors'], sessions=parsed['sessions'])
    if parsed.get('worm_vm'):
        fields['worm_vm'] = parsed['worm_vm']
    return fields


# ---- 14.6: the background checkpoint's block ------------------------------------------------------------------------
CHECKPOINT_AT = 96
CHECKPOINT_LAYOUT = (
    'unified_layout', 'u_executed', 'u_total_usdc', 'u_total_amba', 'u_test_faucet', 'u_directory_count',
    'u_directory', 'u_dir_size', 'u_directory_cap', 'u_rows', 'u_row_size', 'u_accounts', 'u_sections', 'u_section_size',
    'u_sections_cap', 'u_ticks', 'u_orders_cap', 'u_nil',
    's_market', 's_kind', 's_executed', 's_live', 's_product', 's_expiry', 's_words', 's_roll_lots', 's_roll_ticks',
    's_rolls', 's_n', 's_value', 's_k', 's_s', 's_phase', 's_source', 's_credit_owner', 's_credit_limit', 's_short_d',
    's_short_r', 's_oracle_in', 's_oracle_out', 's_ed', 's_eu', 's_sigma', 's_spread_bps', 's_levels', 's_level_size',
    's_orders', 's_order_size', 's_net_lots', 's_range',
    'o_position', 'o_account', 'o_remaining', 'o_next', 'l_head',
    'd_market', 'd_kind', 'd_state', 'd_slot', 'd_root',
    # Contract 18 (14.6's words 156-159): a futures section's position words lie in its futures slot (`s_future`, u32;
    # NIL for a spot section): the pool at u_positions (0 with none), u_position_size apart, u_future_slots of them;
    # s_net_lots and s_range are offsets within a slot.
    'u_positions', 'u_position_size', 'u_future_slots', 's_future')
CHECKPOINT_WORDS = 160
assert CHECKPOINT_AT + len(CHECKPOINT_LAYOUT) == 160
# 14.6: words 2-17 and 40-45 all ones (no single market, no state-level record); 47-50, 72-74, 80-95 zero.
ALL_ONES = tuple(range(2, 18)) + tuple(range(40, 46))
ZERO = tuple(range(47, 51)) + tuple(range(72, 75)) + tuple(range(80, 96))
# Contract 21.6 (the spot house): the house's five fields' offsets inside a Section at words 160-164, past the block
# (the layout kernel then writes 168 words; checkpoint_export.READ_WORDS reads them).
HOUSE_LAYOUT_AT = 160
HOUSE_LAYOUT = ('s_house_target', 's_house_ref', 's_house_ref_n', 's_house_ref_t', 's_house_frozen')


def checkpoint_layout(words):
    """The block's dict (CHECKPOINT_LAYOUT's names) from the layout kernel's words, or {} when word 96 is not
    UNIFCKP1. Checks 14.6's all-ones and zero words. Raises ValueError for a marked block that breaks them."""
    w = [int(x) for x in words]
    if len(w) <= CHECKPOINT_AT or w[CHECKPOINT_AT] != CHECKPOINT_MARK:
        return {}
    if len(w) < CHECKPOINT_WORDS:
        raise ValueError(f'a unified checkpoint layout of {len(w)} words: 160 are written')
    house = range(HOUSE_LAYOUT_AT, HOUSE_LAYOUT_AT + len(HOUSE_LAYOUT)) if spot_house() else range(0)
    if w[0] != 3 or any(w[i] != M64 for i in ALL_ONES) or any(w[i] for i in ZERO):
        raise ValueError('a unified checkpoint layout whose single-market words are not all ones and zeros (14.6)')
    if house and (len(w) < house.stop or not all(w[i] for i in house)):
        raise ValueError('a spot house engine\'s checkpoint layout without its house words (contract 21.6)')
    out = dict(zip(CHECKPOINT_LAYOUT, w[CHECKPOINT_AT:CHECKPOINT_AT + len(CHECKPOINT_LAYOUT)]))
    out.update(zip(HOUSE_LAYOUT, (w[i] for i in house)))
    return out


def validate_checkpoint_layout(L, size):
    """Every engine field and array inside a snapshot of `size` bytes, the strides at least their fields."""
    def fits(at, n):
        return at + n <= size
    if L['u_row_size'] != 48 or L['u_ticks'] != TICKS or not L['u_accounts'] or L['u_accounts'] % 16 or \
            L['u_sections_cap'] > 64 or L['u_directory_cap'] > 1 << 16 or L['u_test_faucet'] + 4 > size:
        raise ValueError('a unified checkpoint layout with another row, tick count or capacities')
    if not all(fits(L[f], 8) for f in ('u_executed', 'u_total_usdc', 'u_total_amba')) or \
            not fits(L['u_directory_count'], 4) or \
            not fits(L['u_rows'], L['u_row_size'] * L['u_accounts']) or \
            not fits(L['u_directory'], L['u_dir_size'] * L['u_directory_cap']) or \
            not fits(L['u_sections'], L['u_section_size'] * L['u_sections_cap']):
        raise ValueError('a unified checkpoint layout outside its snapshot')
    section = L['u_section_size']
    slot = L['u_position_size']
    if L['u_future_slots'] > L['u_sections_cap'] or (L['u_future_slots'] and
                                                     not fits(L['u_positions'], slot * L['u_future_slots'])) or \
            L['s_future'] + 4 > section or \
            L['s_levels'] + 2 * TICKS * L['s_level_size'] > section or \
            L['s_orders'] + L['u_orders_cap'] * L['s_order_size'] > section or \
            L['s_net_lots'] + 8 * L['u_accounts'] > slot or L['s_range'] + 4 * L['u_accounts'] > slot or \
            L['d_root'] + 32 > L['u_dir_size'] or L['o_next'] + 4 > L['s_order_size'] or \
            L['l_head'] + 4 > L['s_level_size'] or \
            any(L[f] + (4 if f == 's_house_frozen' else 8) > section for f in HOUSE_LAYOUT if f in L):
        raise ValueError('a unified checkpoint layout whose section, order, level or entry fields pass their strides')


def snapshot_market_words(state, L, roots):
    """14.3's header and market words laid out of the snapshot `state` (bytes) in the block L, as the card's export
    writes them. ValueError where the card's export would not be agreed on (ok 0): a book that does not walk or holds
    another count than its `live`, rows or positions R..A-1 not zero."""
    view = memoryview(bytes(state)) if not isinstance(state, (bytes, bytearray)) else memoryview(state)
    validate_checkpoint_layout(L, len(view))
    u8 = lambda at: view[at]  # noqa: E731
    u32 = lambda at: struct.unpack_from('<I', view, at)[0]  # noqa: E731
    u64_ = lambda at: struct.unpack_from('<Q', view, at)[0]  # noqa: E731
    A, nil = L['u_accounts'], L['u_nil']
    rows = []
    for a in range(A):
        r = struct.unpack_from('<qq4Q', view, L['u_rows'] + a * L['u_row_size'])
        if a >= roots and any(r):
            raise ValueError(f'account {a} beyond the roots holds a row (the export is not agreed on)')
        rows.append(list(r))
    count = u32(L['u_directory_count'])
    if count > L['u_directory_cap']:
        raise ValueError('the directory count passes its capacity')
    directory, slots = [], []
    for i in range(count):
        e = L['u_directory'] + i * L['u_dir_size']
        market, kind, st, slot = u32(e + L['d_market']), u32(e + L['d_kind']), u32(e + L['d_state']), u32(e + L['d_slot'])
        root = bytes(view[e + L['d_root']:e + L['d_root'] + 32])
        if st == RETIRED:
            directory.append(UC.Entry(market, kind, RETIRED, final=root))
        elif st == LIVE:
            if slot >= L['u_sections_cap']:
                raise ValueError(f'directory entry {i} names slot {slot}')
            directory.append(UC.Entry(market, kind, LIVE, None))
        else:
            raise ValueError(f'directory entry {i} has state {st}')
        slots.append(slot)
    orders_cap, ticks = L['u_orders_cap'], L['u_ticks']
    for i, e in enumerate(directory):
        if e.state != LIVE:
            continue
        base = L['u_sections'] + slots[i] * L['u_section_size']
        g = lambda off, n=8: struct.unpack_from('<Q' if n == 8 else '<I', view, base + off)[0]  # noqa: E731
        words = struct.unpack_from('<3Q', view, base + L['s_words'])
        lots, ticks_ = struct.unpack_from('<2Q', view, base + L['s_roll_lots']), struct.unpack_from(
            '<2Q', view, base + L['s_roll_ticks'])
        sec = UC.Section(market=g(L['s_market'], 4), kind=g(L['s_kind'], 4), executed=g(L['s_executed']),
                         product=g(L['s_product'], 4), expiry=g(L['s_expiry']), words=tuple(words),
                         roll_lots=lots[0] | lots[1] << 64, roll_ticks=ticks_[0] | ticks_[1] << 64,
                         rolls=g(L['s_rolls']), phase=u8(base + L['s_phase']), source=u8(base + L['s_source']),
                         n=g(L['s_n']), value=g(L['s_value']), k=g(L['s_k']), s=g(L['s_s']),
                         credit_owner=g(L['s_credit_owner'], 4), credit_limit=g(L['s_credit_limit']),
                         short_d=g(L['s_short_d']), short_r=g(L['s_short_r']), oracle_in=g(L['s_oracle_in']),
                         oracle_out=g(L['s_oracle_out']), ed=g(L['s_ed']), eu=g(L['s_eu']), sigma=g(L['s_sigma'], 4),
                         spread_bps=g(L['s_spread_bps'], 4),
                         house=tuple(g(L[f], 4 if f == 's_house_frozen' else 8) for f in HOUSE_LAYOUT)
                         if 's_house_target' in L else None)
        if sec.market != e.market or sec.kind != e.kind:
            raise ValueError(f'slot {slots[i]} holds section {sec.market}, its entry names {e.market}')
        future = g(L['s_future'], 4)
        if (sec.kind == FUTURES) != (future != nil) or (future != nil and future >= L['u_future_slots']):
            raise ValueError(f'section {sec.market} holds futures slot {future}')
        if sec.kind == FUTURES:
            at = L['u_positions'] + future * L['u_position_size']
            nets = struct.unpack_from(f'<{A}q', view, at + L['s_net_lots'])
            ranges = struct.unpack_from(f'<{A}I', view, at + L['s_range'])
            if any(nets[roots:]) or any(ranges[roots:]):
                raise ValueError(f'section {sec.market} holds a position beyond the roots')
            sec.positions = {a: (nets[a], ranges[a]) for a in range(A) if nets[a] or ranges[a]}
        walked = 0
        for side in range(2):
            for tick in range(ticks):
                at = u32(base + L['s_levels'] + (side * ticks + tick) * L['s_level_size'] + L['l_head'])
                while at != nil:
                    if at >= orders_cap or walked >= orders_cap:
                        raise ValueError(f'section {sec.market}\'s book does not walk')
                    o = base + L['s_orders'] + at * L['s_order_size']
                    sec.book.setdefault((side, tick), []).append(
                        (u64_(o + L['o_position']), u32(o + L['o_account']), u32(o + L['o_remaining'])))
                    walked += 1
                    at = u32(o + L['o_next'])
        if walked != g(L['s_live'], 4):
            raise ValueError(f'section {sec.market}\'s book holds {walked} orders, its live {g(L["s_live"], 4)}')
        e.section = sec
    u = UState(executed=u64_(L['u_executed']), faucet=u32(L['u_test_faucet']), rows=rows, directory=directory,
               slots=slots)
    if u64(u.total_usdc) != u64_(L['u_total_usdc']) or u64(u.total_amba) != u64_(L['u_total_amba']):
        raise ValueError('the snapshot\'s rows do not sum to its totals')
    return export_market(u, A)


# ---- 14.7: the import ring rows -------------------------------------------------------------------------------------
def ring_row(market, op, source=0, n=0, value=0, account=0, price=0, nonce=0, r1=0, r2=0):
    """A unified ring row (64 bytes): market u32, op u8, source u8, pad[2], n u64, value u64, reserved[40]: account u32,
    price u32, nonce u64, reserved[1] u64, reserved[2] u64, 8 zero bytes."""
    return struct.pack('<IBBxxQQIIQQQ8x', market, op, source, u64(n), u64(value), account, price, u64(nonce), u64(r1),
                       u64(r2))


def ring_fields(row):
    """A ring row's fields by name (14.7), for a status."""
    market, op, source, n, value, account, price, nonce, r1, r2 = struct.unpack('<IBBxxQQIIQQQ8x', row[:64])
    return dict(market=market, op=op, source=source, n=n, value=str(value), account=account, price=price,
                nonce=nonce, r1=r1, r2=r2)


def list_row(market, kind, words, owner=CREDIT_NONE, product=0, expiry=0):
    """A LIST's row (14.7): keyed (id, 20, 0); words the terms or the grid."""
    w0, w1, w2 = (int(x) for x in words)
    return ring_row(market, OP_LIST, kind, 0, w0, owner, product, expiry, w1, w2)


def retire_row(market):
    return ring_row(market, OP_RETIRE)


def roll_row(market, number):
    """A ROLL's row (14.7, the coordinator's ruling of 10 December): the section and n the roll's number (rolls + 1),
    every other field zero; the card applies the roll rule to the section's grid and roll input when it applies it."""
    return ring_row(market, OP_ROLL, 0, number)


def import_body(row):
    """The import request's 64-byte body (TxVector) of a ring row (14.7): version 0, op, side = source, flags 0, market,
    account, price, qty 0, pad 0, nonce, target = n, reserved[0] = value, reserved[1], reserved[2]."""
    market, op, source, n, value, account, price, nonce, r1, r2 = struct.unpack('<IBBxxQQIIQQQ8x', row)
    return struct.pack('<4B5I5Q', 0, op, source, 0, market, account, price, 0, 0, nonce, n, value, r1, r2)


IMPORT_KIND, IMPORT_BYTES, HEADER_BYTES = 7, 104 + 64 + 2, 104   # oracle_gateway.IMPORT_BYTES: no signature (length 0)


def import_request(chain_id, row):
    """The leader's import request of a ring row (settle::import_request, 14.7): the auth domain, the chain id, kind 7,
    the header's market the row's, a 64-byte body; unsigned."""
    out = bytearray(IMPORT_BYTES)
    out[:21] = b'amoeba/tensor/auth/v1'
    out[32:64] = chain_id
    market = struct.unpack_from('<I', row)[0]
    struct.pack_into('<IIIIQQII', out, 64, IMPORT_KIND, market, 0, 0, 0, 0, 64, 0)
    out[HEADER_BYTES:HEADER_BYTES + 64] = import_body(row)
    return bytes(out)


def import_fields(request):
    """(ring row, body tuple) of a unified import request (import_request's form), or None."""
    if len(request) != IMPORT_BYTES or request[:21] != b'amoeba/tensor/auth/v1' or any(request[21:32]) or \
            any(request[168:170]):
        return None
    kind, market, account, pad = struct.unpack_from('<IIII', request, 64)
    nonce, session, body, pad2 = struct.unpack_from('<QQII', request, 80)
    if kind != IMPORT_KIND or account or nonce or session or body != 64 or pad or pad2:
        return None
    b = struct.unpack_from('<4B5I5Q', request, HEADER_BYTES)
    version, op, side, flags, bmarket, baccount, price, qty, bpad, bnonce, target, r0, r1, r2 = b
    if bmarket != market or op not in IMPORT_OPS:
        return None
    return ring_row(bmarket, op, side, target, r0, baccount, price, bnonce, r1, r2), b
