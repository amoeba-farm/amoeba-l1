"""The AMBA/USDC spot market's state on the host (docs/markets.md):
its state export, the grid and its roll at a term's end, and the opening the next term takes from that export.

Plain Python (struct, hashlib), as service_state.py: the driver, the gateway (service/service.py, service_terms.py) and
the stand-in chain (service/fake_chain.py) all import it. service_state.py hands a spot export here (its first word is
SPOT_MARK), so every reader of an export (read_export, export_verdict, recovery_verdict, parse, first_word_difference,
opening_hash_of_export) takes a spot market's too.

The export (FORMAT_SPOT), little-endian u64 words:
- header (10): [SPOT_MARK, executed, live, ok, total_base, total_quote, lots low, lots high, ticks low, high]: the term's
  roll input (the engine's MarketState roll_lots, roll_ticks; u128 as [low, high]): the lots and the lots x tick of every
  fill this term between two accounts (a fill whose taker and maker are one account moves nothing and counts for
  nothing), zero at every opening;
- the grid (3): [lo, step, lot]: tick p costs lo + p * step quote units a lot of `lot` base units;
- one row per market account (6): [base, quote (both two's complement), base_received, base_sent, quote_received,
  quote_sent] (the SpotBalance of section 2);
- each resting order (4): [side*1024+tick, position, account, remaining], in book order (as the futures export);
- the authority words, exactly the futures export's (service_state.authority_words: cursors, sessions, the slots the
  term opened, the opened root, the deprecated set when any, then six zero record words: a spot market never settles);
- with shared USDC (the spot chain in the transfer registry, joined by a registry upgrade: docs/markets.md,
  "USDC between markets"), the transfer section last, the futures' layout ("AMXFER01" .. "AMXEND01",
  service_state.encode_transfer) with base format SPOT_TRANSFER_BASE (8) and its lanes over the quote side: a kind-13
  credit raises a slot's quote, an OUT (CASH op 12) takes free quote; never par rows (no settlement).

The roll (section 3, run at every term end on the export the validators sign, so a pure function of it; the card's is
pinned/sink/tests/core_b_spot.cuh roll): its price is the cost of the term's volume-weighted fill tick (roll_tick:
lots x tick / lots, rounded to the nearest tick, ties up), so one small fill far off moves it little and a self fill not
at all. With none, nothing moves. When that price is more than twice the step's reference (REFERENCE_STEPS steps) the
step doubles, under half of it the step halves (once a roll); then, when the step changed or the tick is outside KEEP
(256..767), the grid is re-centred so that price sits at CENTRE (512), lo moving by whole new steps. A resting order
keeps its price (cost) and its position (its priority): it is placed again on the tick of the new grid with that cost,
or, when the new grid has no such tick in 0..1023, not placed (its reservation lived only in the sums, so its owner's
free rises by it). Nothing else moves: rows, totals and counters carry exactly; the next term's roll input starts at 0.

The opening (opening_digest): H(pad32('amoeba/dev-service/opening/s1'), roots, resting count, chain id, executed,
the grid [lo, step, lot], each root's six row words, each resting order [side*1024+tick, position, account,
remaining], the faucet flag (1 byte), the transfer section when the opening carries one, each root's cursor, the session count and each session's 9 words, then the bridge
recipients and the deprecated set as the futures opening hashes them). The term-end statement signs it (export_hash);
the next term's sinks check the opening against it. The sink's TC_SPOT opening (the engine's service economics, design
section 4 item 6) must take these words and make this digest (its term_end opening_digest computes the roll:
core_b_spot.cuh opening_market, checked against this file by traffic/spot_fuzz.py).
"""
import hashlib
import struct

SPOT_MARK = int.from_bytes(b'SPOTMKT1', 'little')
FORMAT_SPOT = 'amoeba-service-state/spot1'
HEADER_WORDS, GRID_WORDS, ROW_WORDS, ORDER_WORDS = 10, 3, 6, 4
ROW_FIELDS = ('base', 'quote', 'base_received', 'base_sent', 'quote_received', 'quote_sent')
BASE, QUOTE, BASE_RECEIVED, BASE_SENT, QUOTE_RECEIVED, QUOTE_SENT = range(6)
ASSET_QUOTE, ASSET_BASE = 0, 1            # a cash op's asset, in its side (0 USDC, 1 AMBA)
ASSETS = {ASSET_QUOTE: 'USDC', ASSET_BASE: 'AMBA'}
TICKS, T = 1024, 1023
CENTRE, KEEP = 512, (256, 767)
REFERENCE_STEPS = 1000                    # a step is about 0.1% of its reference price (design section 1)
TRANSFER_BASE = 8                         # the transfer section's base format of a spot export (service_state)
LOT = 10 ** 13                            # 10,000 AMBA (10^-9 units) a lot
TOTAL_MAX = 1 << 62                       # each asset's total in a market (CO_TOTAL_MAX)
USDC_ATOMS, AMBA_ATOMS = 10 ** 6, 10 ** 9
# A 32-byte domain as every other (the futures' opening/v2): 'opening-spot/v1' was 34 bytes, longer than the pad.
OPENING_DOMAIN = b'amoeba/dev-service/opening/s1'.ljust(32, b'\0')
assert len(OPENING_DOMAIN) == 32


def is_spot(raw):
    return len(raw) >= 8 and struct.unpack_from('<Q', raw)[0] == SPOT_MARK


def signed(v):
    return v - (1 << 64) if v >> 63 else v


# ---- the grid ----------------------------------------------------------------------------------------------------
def grid_valid(lo, step, lot):
    """tc/market.cuh spot_grid_valid: whole steps and lots, every tick's cost and a lot within a market's total."""
    return step >= 1 and 1 <= lot <= TOTAL_MAX and 0 <= lo <= TOTAL_MAX and step <= (TOTAL_MAX - lo) // T


def cost(grid, tick):
    lo, step, _ = grid
    return lo + tick * step


def tick_of(grid, price):
    """The tick whose cost is `price` exactly, or None."""
    lo, step, _ = grid
    if price < lo or (price - lo) % step:
        return None
    t = (price - lo) // step
    return t if t <= T else None


def centred(price, step, lot):
    """The grid of step `step` with `price` on CENTRE (on the highest tick below it that keeps lo >= 0)."""
    at = min(CENTRE, price // step)
    return [price - at * step, step, lot]


def initial_grid(centre_cost, lot=LOT):
    """A chain's first grid: the step about 0.1% of the centre price (REFERENCE_STEPS steps), the centre on tick 512.
    `centre_cost`: quote units a lot (the opener's placement, design section 8 question 2: never a feed)."""
    centre_cost = int(centre_cost)
    if centre_cost <= 0:
        raise ValueError('the first grid needs a centre price above 0')
    grid = centred(centre_cost, max(1, (centre_cost + REFERENCE_STEPS // 2) // REFERENCE_STEPS), lot)
    if not grid_valid(*grid):
        raise ValueError(f'no grid holds a centre of {centre_cost}')
    return grid


def roll_tick(roll_input):
    """The term's volume-weighted fill tick, rounded to the nearest (ties up); None with no counted fill. `roll_input`:
    (lots, lots x tick) of the term's fills between two accounts."""
    lots, ticks = (int(x) for x in roll_input)
    return (2 * ticks + lots) // (2 * lots) if lots else None


def roll(grid, roll_input, resting):
    """Section 3 at a term's end: (new grid, the resting orders placed again on it, the orders not placed).
    `roll_input`: the term's (lots, lots x tick) (roll_tick; none: nothing moves). Every order keeps its position and
    its cost."""
    lo, step, lot = (int(x) for x in grid)
    at = roll_tick(roll_input)
    if at is None:
        return [lo, step, lot], [dict(o) for o in resting], []
    price = cost(grid, at)
    new_step = step
    if price > 2 * step * REFERENCE_STEPS:
        new_step = step * 2
    elif 2 * price < step * REFERENCE_STEPS and step >= 2:
        new_step = step // 2
    if new_step == step and KEEP[0] <= at <= KEEP[1]:
        return [lo, step, lot], [dict(o) for o in resting], []
    new = centred(price, new_step, lot)
    if not grid_valid(*new):
        return [lo, step, lot], [dict(o) for o in resting], []      # no grid holds it: the term's grid stays
    placed, dropped = [], []
    for o in resting:
        tick = tick_of(new, cost(grid, o['price']))
        if tick is None:
            dropped.append(dict(o))
        else:
            placed.append(dict(o, price=tick))
    return new, placed, dropped


# ---- the export ----------------------------------------------------------------------------------------------------
def market_words(accounts, live):
    return HEADER_WORDS + GRID_WORDS + ROW_WORDS * accounts + ORDER_WORDS * live


def transfer_suffix(raw):
    """(the words before it, the transfer section) of a spot export's bytes; (raw, b'') without one. The section is last,
    found by its end marker and the length word before it, its start marker at that length back."""
    n = len(raw)
    if n < 80 or raw[n - 8:] != b'AMXEND01':
        return raw, b''
    length = struct.unpack_from('<Q', raw, n - 16)[0]
    if length % 8 or not 80 <= length <= n or raw[n - length:n - length + 8] != b'AMXFER01':
        raise ValueError('a spot export ends with a transfer section marker but holds no section')
    return raw[:n - length], raw[n - length:]


def words(executed, total_base, total_quote, roll_input, grid, rows, resting, accounts, authority=(), transfer=b''):
    """The export's words: `roll_input` (the term's lots and lots x tick), `rows` (one six-word row per root, padded to
    `accounts` market rows), `resting` (dicts side, price, position, account, remaining, in book order), then the
    authority words, then the transfer section's (`transfer`, bytes; none without shared USDC)."""
    lots, ticks = (int(x) for x in roll_input)
    mask = (1 << 64) - 1
    out = [SPOT_MARK, int(executed), len(resting), 1, int(total_base), int(total_quote),
           lots & mask, lots >> 64, ticks & mask, ticks >> 64]
    out += [int(x) for x in grid]
    for row in rows:
        out += [int(v) & (1 << 64) - 1 for v in row]
    out += [0] * (ROW_WORDS * (accounts - len(rows)))
    for o in resting:
        out += [o['side'] * 1024 + o['price'], o['position'], o['account'], o['remaining']]
    return out + list(authority) + (list(struct.unpack(f'<{len(transfer) // 8}Q', transfer)) if transfer else [])


def parse(raw, accounts, roots, market=None, group=None):
    """A spot export's words as a dict: spot True, executed, total_base, total_quote (also `total`), roll (the term's
    lots and lots x tick), grid, rows
    (one six-word row per root, base and quote signed), resting (dicts by position), and the authority as
    service_state.parse gives it (cursors, sessions, opened, opened_root, settlement None, and changed, root_slh,
    opened_init, deprecated when present). The rows above `roots` must be empty, the record words zero. A transfer
    section (shared USDC) is checked over the quote column (service_state.decode_transfer, spot) and given as
    transferSection and transferBase, and with the trusted registry `group` (bytes) as `marketTransfer`."""
    import service_state as SS
    if not is_spot(raw) or len(raw) % 8:
        raise ValueError('not a spot market export')
    raw, section = transfer_suffix(raw)
    w = struct.unpack(f'<{len(raw) // 8}Q', raw)
    _, executed, live, _, total_base, total_quote, lots_lo, lots_hi, ticks_lo, ticks_hi = w[:HEADER_WORDS]
    roll_input = (lots_hi << 64 | lots_lo, ticks_hi << 64 | ticks_lo)
    at = market_words(accounts, live)
    if len(w) < at + 2:
        raise ValueError('a spot export\'s length does not match its accounts and resting orders')
    grid = list(w[HEADER_WORDS:HEADER_WORDS + GRID_WORDS])
    if not grid_valid(*grid):
        raise ValueError(f'a spot export holds no grid a market can hold: {grid}')
    base = HEADER_WORDS + GRID_WORDS
    rows = [list(w[base + ROW_WORDS * a:base + ROW_WORDS * (a + 1)]) for a in range(accounts)]
    if any(any(row) for row in rows[roots:]):
        raise ValueError('the chain state has an account beyond the genesis roots')
    for row in rows:
        row[BASE], row[QUOTE] = signed(row[BASE]), signed(row[QUOTE])
    at_orders = base + ROW_WORDS * accounts
    resting = []
    for i in range(live):
        key, position, account, remaining = w[at_orders + ORDER_WORDS * i:at_orders + ORDER_WORDS * (i + 1)]
        resting.append(dict(position=position, account=account, side=key // 1024, price=key % 1024,
                            remaining=remaining))
    resting.sort(key=lambda r: r['position'])
    # The authority, read by service_state.parse over a futures-shaped stand-in of the market words (the same tail).
    shaped = struct.pack(f'<{4 + 4 * accounts}Q', executed, 0, 0, 1, *([0] * 4 * accounts)) + raw[8 * at:]
    state = SS.parse(shaped, accounts, roots)
    if state.get('settlement') is not None or 'credit_owner' in state or 'oracle' in state or \
            'transferSection' in state or 'worm_vm' in state:
        raise ValueError('a spot export carries no settlement, credit line, oracle totals, transfers or v2 bank')
    if sum(r[BASE] for r in rows) != total_base or sum(r[QUOTE] for r in rows) != total_quote:
        raise ValueError('a spot export\'s rows do not sum to its totals')
    state.update(spot=True, executed=executed, total_base=total_base, total_quote=total_quote, total=total_quote,
                 roll=roll_input, grid=grid, rows=rows[:roots], resting=resting)
    if section:
        transfer = SS.decode_transfer(section, market, roots, [r[QUOTE] for r in rows[:roots]], False, group, spot=True)
        state.update(transferSection=section, transferBase=transfer['baseFormat'])
        if group is not None:
            state['marketTransfer'] = transfer
    return state


def export_header(role, genesis, market, accounts, raw, last_row):
    """service_state.export_header of a spot export (FORMAT_SPOT): the words checked (parse) and described."""
    if not is_spot(raw) or len(raw) % 8:
        raise ValueError('not a spot market export')
    w = struct.unpack(f'<{len(raw) // 8}Q', raw)
    live = w[2]
    at = market_words(accounts, live)
    if len(w) < at + 2:
        raise ValueError('a spot export\'s length does not match its accounts and resting orders')
    roots, sessions = w[at], w[at + 1]
    state = parse(raw, accounts, roots, market)
    section = state.get('transferSection')
    extra = {}
    if section:
        import service_state as SS
        extra = dict(baseFormat=state['transferBase'], transferGroup=section[32:64].hex(),
                     transferWords=len(section) // 8, transferHash=SS.transfer_hash(section).hex())
    return dict(format=FORMAT_SPOT, validator=role, genesis=genesis, market=market, accounts=accounts, live=live,
                roots=roots, sessions=sessions, words=len(raw) // 8, sha256=hashlib.sha256(raw).hexdigest(),
                market_sha256=hashlib.sha256(raw[:8 * at]).hexdigest(), position=last_row['ordered'],
                node=last_row['node'], state_root=last_row['state_root'], **extra)


def first_difference(a, b, accounts):
    """Where two spot exports first differ, in words a person reads."""
    import service_state as SS
    wa, wb = struct.unpack(f'<{len(a) // 8}Q', a), struct.unpack(f'<{len(b) // 8}Q', b)
    names = ('mark', 'executed', 'live', 'ok', 'total_base', 'total_quote', 'roll lots low', 'roll lots high',
             'roll ticks low', 'roll ticks high', 'grid lo', 'grid step', 'grid lot')
    live = wa[2] if len(wa) > 2 else 0
    at = market_words(accounts, live)
    for i in range(min(at, max(len(wa), len(wb)))):
        x, y = (wa[i] if i < len(wa) else None), (wb[i] if i < len(wb) else None)
        if x == y:
            continue
        if i < len(names):
            return f'{names[i]} {x} != {y}'
        base = HEADER_WORDS + GRID_WORDS
        if i < base + ROW_WORDS * accounts:
            account, field = divmod(i - base, ROW_WORDS)
            return f'account {account} {ROW_FIELDS[field]} {x} != {y}'
        order, field = divmod(i - base - ROW_WORDS * accounts, ORDER_WORDS)
        return f'resting order {order} {("side*1024+tick", "position", "account", "remaining")[field]} {x} != {y}'
    shaped = [struct.pack(f'<{4 + 4 * accounts}Q', w[1], 0, 0, 1, *([0] * 4 * accounts)) + r[8 * at:]
              for w, r in ((wa, a), (wb, b))]
    return SS.first_word_difference(*shaped, accounts)


# ---- the next opening ----------------------------------------------------------------------------------------------
def opening_section(grid, rows):
    """The opening's `spot` entry (the manifest's): the grid and the base side's three columns (the quote side is the
    opening's collateral, received and sent). A term opens with no roll input."""
    return dict(grid=[int(x) for x in grid], base=[int(r[BASE]) for r in rows],
                baseReceived=[int(r[BASE_RECEIVED]) for r in rows], baseSent=[int(r[BASE_SENT]) for r in rows])


def next_opening(state):
    """The economic part of the opening the next term takes from a parsed spot export (parse): the roll applied
    (roll), the rows as they are. Returns (fields, dropped): fields collateral (the quote), net (zeros), received and
    sent (the quote's), resting, executed, cursors, sessions, spot; dropped the orders the new grid does not place."""
    grid, resting, dropped = roll(state['grid'], state['roll'], state['resting'])
    rows = state['rows']
    return dict(collateral=[int(r[QUOTE]) for r in rows], net=[0] * len(rows),
                received=[int(r[QUOTE_RECEIVED]) for r in rows], sent=[int(r[QUOTE_SENT]) for r in rows],
                resting=resting, executed=state['executed'], cursors=state['cursors'], sessions=state['sessions'],
                spot=opening_section(grid, rows),
                **({'marketTransfer': state['marketTransfer']} if state.get('marketTransfer') else {})), dropped


def rows_of(opening):
    """An opening's six-word rows from its quote columns and its `spot` entry."""
    s = opening['spot']
    return [[s['base'][a], q, s['baseReceived'][a], s['baseSent'][a], r, snt]
            for a, (q, r, snt) in enumerate(zip(opening['collateral'], opening['received'], opening['sent'], strict=True))]


def check_opening(opening, roots):
    """The spot entry an opening may carry (genesis.opening_of): the grid valid, every row's six words in range, the
    resting orders inside it, no futures position, no settlement, credit line, oracle totals, transfers or v2 bank.
    Raises ValueError."""
    s = opening.get('spot') or {}
    grid = [int(x) for x in s.get('grid') or ()]
    if len(grid) != 3 or not grid_valid(*grid):
        raise ValueError(f'a spot opening\'s grid is [lo, step, lot] a market can hold: {grid}')
    if any(len(s.get(k) or ()) != roots for k in ('base', 'baseReceived', 'baseSent')):
        raise ValueError('a spot opening has one base, base received and base sent a root')
    rows = rows_of(opening)
    if any(v < 0 or v >= 1 << 63 for row in rows for v in row):
        raise ValueError('a spot row\'s words are non-negative')
    if sum(r[BASE] for r in rows) > TOTAL_MAX or sum(r[QUOTE] for r in rows) > TOTAL_MAX:
        raise ValueError('a spot market\'s totals are at most 2^62')
    if any(opening.get('net') or ()):
        raise ValueError('a spot market holds no position')
    for name in ('settlement', 'credit_owner', 'oracle_in', 'worm_vm'):
        if opening.get(name):
            raise ValueError(f'a spot market carries no {name}')
    if opening.get('marketTransfer') and (opening['marketTransfer'].get('par') or
                                          opening['marketTransfer'].get('baseFormat') != TRANSFER_BASE):
        raise ValueError('a spot market\'s transfer section has the spot base format and no par rows')
    # Every resting order's reservation inside its owner's row (both frees >= 0), as the card's opening checks.
    bids, asks = {}, {}
    for o in opening.get('resting') or ():
        if o['side'] == 0:
            bids[o['account']] = bids.get(o['account'], 0) + o['remaining'] * cost(grid, o['price'])
        else:
            asks[o['account']] = asks.get(o['account'], 0) + o['remaining'] * grid[2]
    if any(v > rows[a][QUOTE] for a, v in bids.items()) or any(v > rows[a][BASE] for a, v in asks.items()):
        raise ValueError('a resting order reserves more than its owner holds')
    return opening


def opening_digest(opening, roots=None, transfer=None):
    """The spot opening's hash (the module docstring), bytes. `opening`: a manifest or opening dict (genesis.opening_of's
    shape with its `spot` entry). `transfer`: the transfer section's bytes (an export's, the statement's side); else the
    opening's `marketTransfer` encoded (service_state.opening_transfer_section), none without one."""
    import service_state as SS
    rows = rows_of(opening)
    roots = len(rows) if roots is None else roots
    resting = sorted(opening.get('resting') or (), key=lambda o: o['position'])
    chain = bytes.fromhex(opening['chain']) if opening.get('chain') else bytes(32)
    s = opening['spot']
    out = bytearray(OPENING_DOMAIN + struct.pack('<QQ', roots, len(resting)) + chain +
                    struct.pack('<Q', int(opening.get('executed') or 0)))
    out += struct.pack('<3Q', *[int(x) for x in s['grid']])
    for row in rows:
        out += struct.pack('<6Q', *[int(v) & (1 << 64) - 1 for v in row])
    for o in resting:
        out += struct.pack('<QQQQ', o['side'] * 1024 + o['price'], o['position'], o['account'], o['remaining'])
    out += bytes([1 if opening.get('test_faucet') else 0])
    if transfer is None and opening.get('marketTransfer'):
        transfer = SS.opening_transfer_section(dict(opening, spot=True))
    out += transfer or b''
    cursors = [(0, 0, 0)] * roots
    for account, row in (opening.get('cursors') or {}).items():
        cursors[int(account)] = tuple(row)
    out += b''.join(struct.pack('<QQQ', *c) for c in cursors)
    sessions = opening.get('sessions') or []
    out += struct.pack('<Q', len(sessions))
    for v in sessions:
        out += struct.pack('<9Q', SS.session_word0(v), v['id'], v['granted_at'],
                           *struct.unpack('<4Q', bytes.fromhex(v['key'])), v['top'], v['used'])
    recipients = opening.get('bridge_recipients') or {}
    if recipients:
        items = sorted(((int(a), bytes.fromhex(r)) for a, r in recipients.items()), key=lambda x: x[0])
        out += SS.BRIDGE_RECIPIENTS_DOMAIN + struct.pack('<Q', len(items))
        for a, who in items:
            out += struct.pack('<Q', a) + who
    deprecated = int(opening.get('deprecated') or 0)
    if deprecated:
        out += SS.pad32('amoeba/tensor/deprecated/v1') + struct.pack('<I', deprecated)
    return hashlib.sha256(bytes(out)).digest()


def opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients=None, deprecated=None,
                           activation=None, upgrade=None):
    """service_state.opening_hash_of_export for a spot export: the digest of the opening the next term takes from it
    (next_opening: the roll applied), with the chain id it names, the faucet flag it keeps, the carried bridge
    recipients and the deprecated set the statements sign (the export's when None). Shared USDC: the export's transfer
    section carried as it is; `upgrade` (a registry G'): that section upgraded (service_state.upgrade_section);
    `activation` (a registry G, the spot chain's base-format end joining the group): a fresh section with a zero lane a
    peer, the spot base format (the chain must be a peer of G with its roots; no faucet)."""
    import service_state as SS
    state = parse(raw, accounts, roots)
    fields, _ = next_opening(state)
    section = state.get('transferSection') or b''
    if activation is not None and upgrade is not None:
        raise ValueError('a term end activates or upgrades, not both')
    if upgrade is not None:
        if not section:
            raise ValueError('a registry upgrade needs an activated predecessor')
        section = SS.upgrade_section(section, upgrade)
    if activation is not None:
        from bridge_validators import parse_group
        if section:
            raise ValueError('the market already activated transfers')
        local = next((m for m, r, c in parse_group(activation)['peers'] if c == chain and r == roots), None)
        if local is None or test_faucet:
            raise ValueError('activation differs from the funded predecessor')
        section = SS.encode_transfer(SS.initial_transfer(activation, TRANSFER_BASE), local, roots,
                                     [int(r[QUOTE]) for r in state['rows']], False, spot=True)
    deprecated = int(state.get('deprecated') or 0) if deprecated is None else int(deprecated)
    return opening_digest(dict(fields, chain=chain.hex(), test_faucet=bool(test_faucet),
                               bridge_recipients=bridge_recipients or {}, deprecated=deprecated), roots, section)


# ---- prices for people ---------------------------------------------------------------------------------------------
def usdc_per_amba(price, lot=LOT):
    """`price` (quote units a lot) as USDC per AMBA, a decimal string: cost / (lot in AMBA) / 10^6."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 40
        value = Decimal(int(price)) * AMBA_ATOMS / (Decimal(int(lot)) * USDC_ATOMS)
    text = format(value.normalize(), 'f')
    return text


def cost_of_usdc_per_amba(text, lot=LOT):
    """A price in USDC per AMBA (a decimal string) as quote units a lot, rounded to the nearest unit."""
    from decimal import Decimal, ROUND_HALF_EVEN, localcontext
    with localcontext() as ctx:
        ctx.prec = 40
        value = Decimal(str(text)) * USDC_ATOMS * Decimal(int(lot)) / AMBA_ATOMS
        return int(value.to_integral_value(rounding=ROUND_HALF_EVEN))
