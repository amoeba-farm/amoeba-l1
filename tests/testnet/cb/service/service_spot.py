"""The AMBA/USDC spot market in the service (docs/markets.md): the reader's
replay of a spot market (SpotMarket, service_market.Market's spot form), the opening a spot chain starts with, and the
API's shapes with the spot conversion.

A spot market is declared as any other with `:spot` after its client port (service.py --market
AMBA=ID:BUNDLE:DEVICES:PORT:spot; start.sh's L1SVC_MARKETS form AMBA=ID:DEVICES:PORT:spot; ID a market id no chain has used). Its term's manifest
carries the quote side (USDC) where a futures market carries its collateral (`collateral`, `received`, `sent`; `net`
all zero) and the rest in `spot` (spot_state.opening_section: the grid, the base side's three columns). Market.of builds a SpotMarket for such a manifest, so the gateway's replay, the stand-in chain and a
restarted gateway's replay all take it.

The replay (SpotMarket.apply), every applied request in chain position order against the book (ReplayBook over
traffic/oracle.py SpotBook, the engine's reference), its outcome compared with the chain's own reply as for the futures
(service_link.ChainLink.commit):
- TRADE: limit and cancel (ticks of the term's grid);
- CASH: deposit (the test faucet's only) and withdraw, the asset in `side` (0 USDC, 1 AMBA);
- kind 12, the validators' observed USDC deposit: into the quote;
- kind 23, the validators' observed AMBA (bridge_validators.fund_request: the ledger's figure deposited - staked under
  "amoeba/bridge/deposit-amba/v1", the form a VM-on market takes as worm stake): into the base. On a spot chain it is
  the spot base side's deposit and nothing else, and a VM-on market's AMBA ledger is never this chain's (a ledger is per
  recipient, a recipient per chain id): one AMBA atom backs one thing;
- every other kind (keys, grants, OPEN, backups, ...) as the futures market's (service_market.Market.apply).

Prices for people: tick p costs cost(p) = lo + p * step USDC units a lot of 10,000 AMBA; a price in USDC per AMBA is
cost(p) / 10,000 / 10^6 (spot_state.usdc_per_amba), an amount in AMBA is lots x 10,000.
"""
from bisect import insort
import hashlib
import struct

import fixture as F
import bridge_validators as BV
import service_state as SS
import spot_state as SP
from service_market import Authority, Market
from service_wire import OP_DEPOSIT, OP_WITHDRAW, ROOT_KINDS, UNKNOWN_OP, parse_leader_row_record
from oracle import SpotBook  # traffic/: the engine's reference book

FUND_KIND = BV.FUND_KIND        # kind 23: the validators' observed AMBA (bridge_validators.fund_request)


class ReplayBook(SpotBook):
    """traffic/oracle.py SpotBook (the engine's reference, written from the design's rules apart from the CUDA) with
    what the service reads of it: the grid, both totals by name, each asset's free, the last fill's cost (for display
    only: the roll's input is SpotBook.roll, the term's fills between two accounts, as the engine's state keeps it),
    and the carried book placed at the opening."""

    # What the futures' shared-USDC views read of a book, as a spot book has them (shared_usdc.py): never closed, no
    # credit line, no oracle cash, no short settlement (so no par).
    phase, s = 0, 0
    credit_owner, credit_limit, short_d, short_r = 0xFFFFFFFF, 0, 0, 0
    oracle_in = oracle_out = 0

    def __init__(self, grid, accounts, capacity, market=0, faucet=False):
        super().__init__(*grid, accounts=accounts, capacity=capacity, market=market, faucet=faucet)
        self.last = 0
        self.par = {}

    def free(self, acct, asset=SP.ASSET_QUOTE):
        """An asset's free; the quote's (USDC, what shared USDC moves) by default."""
        return super().free(acct, asset)

    def apply(self, ev):
        """SpotBook's events, and shared USDC's on the quote side (the engine's TC_SPOT x TC_MARKET_TRANSFER, not built:
        docs/markets.md): ('transfer_in', acct, amount) credits a slot's quote,
        ('transfer_out', acct, amount) takes 0 < amount <= its free quote; the quote total moves with them, the bridge
        counters do not."""
        if ev[0] not in ('transfer_in', 'transfer_out'):
            return super().apply(ev)
        self.pos += 1
        self.fills = []
        acct, amount = int(ev[1]), int(ev[2])
        row = self.rows[acct] if acct < len(self.rows) else None
        if row is None:
            reason = 5
        elif ev[0] == 'transfer_in':
            reason = 15 if self.total[1] + amount > SP.TOTAL_MAX or row[SP.QUOTE] + amount >= 1 << 63 else 0
        else:
            reason = 8 if amount == 0 else 15 if amount > self.free(acct) else 0
        if reason:
            return [1, reason, 0, 0, 0, 0]
        sign = 1 if ev[0] == 'transfer_in' else -1
        row[SP.QUOTE] += sign * amount
        self.total[1] += sign * amount
        return [0, 0, 0, 0, 0, amount]

    @property
    def grid(self):
        return [self.lo, self.step, self.lot]

    @property
    def total_base(self):
        return self.total[0]

    @property
    def total_quote(self):
        return self.total[1]

    def free_base(self, acct):
        return self.free(acct, SP.ASSET_BASE)

    def free_quote(self, acct):
        return self.free(acct, SP.ASSET_QUOTE)

    def best(self, side):
        p = self.prices[side]
        return (p[-1] if side == 0 else p[0]) if p else None

    def limit(self, acct, side, price, qty, out):
        reason = super().limit(acct, side, price, qty, out)
        if self.fills:
            self.last = self.cost(self.fills[-1][2])      # every fill, a self fill too, at the resting order's price
        return reason

    def load(self, rows):
        """The opening's rows (six words each); the totals are the rows' sums; the term's roll input starts at zero."""
        for a, row in enumerate(rows):
            self.rows[a][:] = [int(v) for v in row]
        self.total = [sum(r[SP.BASE] for r in rows), sum(r[SP.QUOTE] for r in rows)]
        self.roll = [0, 0]

    def place(self, position, account, side, price, remaining):
        """A carried resting order at its own position (the opening's book, in position order)."""
        level = self.levels.get((side, price))
        if level is None:
            level = self.levels[(side, price)] = []
            insort(self.prices[side], price)
        order = [position, account, remaining]
        level.append(order)
        self.mine[account][position] = (side, price, order)
        self.orders += 1

    def book_order(self):
        """The resting orders in book order (side 0 then 1, ticks ascending, time priority a tick), as the export."""
        return [dict(side=side, price=price, position=o[0], account=o[1], remaining=o[2])
                for side in (0, 1) for price in self.prices[side] for o in self.levels[(side, price)]]


def spot_book(grid, accounts, capacity, market=0, faucet=False):
    """The book the replay runs: ReplayBook over the engine's reference SpotBook."""
    return ReplayBook(grid, accounts, capacity, market, faucet)


def is_spot(manifest):
    return bool((manifest or {}).get('spot'))


def first_opening(roots, centre_cost, lot=SP.LOT, allocation=0):
    """A spot chain's first opening (its economic part): no AMBA or USDC but `allocation` USDC a root (0 on a backed
    chain: every unit comes through the bridge), the grid centred on `centre_cost` (spot_state.initial_grid; the
    opener's placement, never a feed), no fill yet."""
    grid = SP.initial_grid(centre_cost, lot)
    return dict(collateral=[allocation] * roots, net=[0] * roots, received=[0] * roots, sent=[0] * roots,
                spot=dict(grid=grid, base=[0] * roots, baseReceived=[0] * roots, baseSent=[0] * roots))


class SpotMarket(Market):
    """The spot form of service_market.Market: the SpotBook in chain position order, the fills and the resting book
    for display, the authority (as the futures market's). `book.rows[a]` is [base, quote, base_received, base_sent,
    quote_received, quote_sent]."""

    spot = True

    def __init__(self, manifest, mark=None):
        roots = len(manifest['collateral'])
        s = manifest['spot']
        self.grid = [int(x) for x in s['grid']]
        self.genesis_keys = ()
        self.previous_mark = mark
        self.terms = list(manifest.get('terms') or ())
        self.faucet = bool(manifest.get('test_faucet'))
        book = self.book = spot_book(self.grid, roots, SS.market_orders(roots), int(manifest.get('market') or 0),
                                     self.faucet)
        rows = SP.rows_of(manifest)
        book.load(rows)
        carried = 'executed' in manifest
        for o in sorted((manifest.get('resting') or []) if carried else [], key=lambda o: o['position']):
            book.place(o['position'], o['account'], o['side'], o['price'], o['remaining'])
        self.authority = Authority(roots, manifest.get('cursors'), manifest.get('sessions'),
                                   keyless_from=manifest.get('keyless_from'), opened=manifest.get('opened'),
                                   root_slh=dict(manifest.get('root_slh') or {}),
                                   deprecated=manifest.get('deprecated') or 0)
        self.opening = [r[SP.QUOTE] for r in rows]
        self.position = book.pos = int(manifest.get('executed') or 0)
        self.backup_applied = {}
        self.worm_vm = None
        self.fills = []
        self.placed = {}
        self.applied = 0
        self.settlement = None
        self.credit = None
        self.oracle_cash = False
        self.transfer = None
        self.market_id = manifest.get('market')
        transfer = manifest.get('marketTransfer')
        if transfer is not None:
            # Shared USDC on the quote side (the spot base format: spot_state.TRANSFER_BASE), as Market's own.
            quote = [r[SP.QUOTE] for r in rows]
            SS.encode_transfer(transfer, self.market_id, roots, quote, False, spot=True)
            registry = BV.parse_group(bytes.fromhex(transfer['group']))
            self.home = registry['home']
            self.peers = {m: (r, c) for m, r, c in registry['peers']}
            self.lanes = {lane['marketId']: dict(lane) for lane in transfer['lanes']}
            self.transfer = dict(transfer, lanes=list(self.lanes.values()))
        # The orders the roll before this term did not place (spot_state.roll), to tell their owners (the API).
        self.dropped_at_roll = list(manifest.get('spotDropped') or ())

    @classmethod
    def of(cls, manifest, mark=None):
        return cls(manifest, mark)

    # -- the asset counters (the bridge reads these, never the rows by index) --
    def counters(self, account, asset='USDC'):
        """(received, sent) of the account's `asset` in this market."""
        row = self.book.rows[account]
        if asset == 'AMBA':
            return row[SP.BASE_RECEIVED], row[SP.BASE_SENT]
        return row[SP.QUOTE_RECEIVED], row[SP.QUOTE_SENT]

    def held(self, account, asset='USDC'):
        return self.book.rows[account][SP.BASE if asset == 'AMBA' else SP.QUOTE]

    def free(self, account, asset='USDC'):
        return self.book.free_base(account) if asset == 'AMBA' else self.book.free_quote(account)

    def total(self, asset='USDC'):
        return self.book.total_base if asset == 'AMBA' else self.book.total_quote

    def withdraw_after(self, request, account):
        """The account's sent total of the asset a CASH withdraw names (its side), after it applied."""
        return self.counters(account, 'AMBA' if request[F.HEADER_BYTES + 2] == SP.ASSET_BASE else 'USDC')[1]

    def apply(self, position, request, ms, backup=False, leaf_id=None):
        if position != self.position + 1:
            raise RuntimeError(f'chain position {position} after {self.position}: a committed request is missing')
        if parse_leader_row_record(request) is not None:
            return super().apply(position, request, ms, backup, leaf_id)
        kind, _, account, _, nonce, session = struct.unpack_from('<IIIIQQ', request, 64)
        amba_in = kind == FUND_KIND and request[:32] == BV.AUTH_DOMAIN
        economic = kind in (F.TRADE, F.CASH, BV.DEPOSIT_KIND) or amba_in
        if not economic or (kind in ROOT_KINDS and not backup and self.authority.slh(account) is not None):
            return super().apply(position, request, ms, backup, leaf_id)   # keys, grants, OPEN, a backup's opening
        if kind == F.CASH and request[105] == 12 and self.transfer is not None:
            self.position, self.applied = position, self.applied + 1
            return self.move(request, False)       # shared USDC out of the quote (Market.move, ReplayBook's transfer_out)
        self.position = position
        self.applied += 1
        book = self.book
        if kind == BV.DEPOSIT_KIND:
            # USDC the validators observed (kind 12, bridge_chain.cuh; TC_SPOT: the quote, OP_BRIDGE_IN side 0).
            _, _, account, total, _ = BV.parse_deposit(request)
            out = book.apply(('bridge_in', account, SP.ASSET_QUOTE, total))
            self.check_position(position)
            named = BV.deposit_key_hash(request)
            if named is not None and book.rows[account][SP.QUOTE_RECEIVED]:
                self.authority.fund(account, named)     # an opening deposit binds the keyless slot to its key
            return self.outcome('bridge-in', out, asset='USDC')
        if amba_in:
            # AMBA the validators observed (kind 23's form): the base, OP_BRIDGE_IN side 1. An opening one (its body
            # names a key) binds the keyless slot to that key once it credited it, as kind 12's does.
            _, _, account, total, _ = BV.parse_fund(request, opening=True)
            out = book.apply(('bridge_in', account, SP.ASSET_BASE, total))
            self.check_position(position)
            named = BV.fund_key_hash(request)
            if named is not None and book.rows[account][SP.BASE_RECEIVED]:
                self.authority.fund(account, named)
            return dict(self.outcome('bridge-in-amba', out, asset='AMBA'), wire_kind=FUND_KIND)
        if kind == F.CASH:
            self.authority.consume(account)
        else:
            v = self.authority.find(account, session)
            if v is not None:
                self.authority.use(v, nonce)
        _, op, side, _, _, account, price, qty, _, _, target, amount, r1, r2 = F.TRADE_BODY.unpack_from(
            request, F.HEADER_BYTES)
        if kind == F.CASH:
            if (r1 or r2) and op != OP_WITHDRAW:
                raise RuntimeError(f'position {position}: a cash op {op} with reserved[1..2] is not one the chain admits')
            if op == OP_DEPOSIT and not self.faucet:
                book.pos += 1
                book.fills = []
                out = [1, UNKNOWN_OP, 0, 0, 0, 0]     # do_cash: no faucet, no deposit
            elif op in (OP_DEPOSIT, OP_WITHDRAW):
                out = book.apply(('deposit' if op == OP_DEPOSIT else 'withdraw', account, side, amount))
            else:
                raise RuntimeError(f'cash op {op} is not one a spot market takes')
            self.check_position(position)
            return self.outcome('deposit' if op == OP_DEPOSIT else 'withdraw', out,
                                asset=SP.ASSETS.get(side, str(side)))
        if op == F.OP_LIMIT:
            out = book.apply(('limit', account, side, price, qty))
        elif op == F.OP_CANCEL:
            out = book.apply(('cancel', account, side, price, target))
        else:
            raise RuntimeError(f'trade op {op} is not one this reader knows')
        self.check_position(position)
        # A repaired reply can arrive before an earlier position is known. Its
        # fills became committed to this tape only after that position.
        if book.fills and self.fills:
            ms = max(ms, self.fills[-1]['ms'])
        for n, (maker_position, maker, fill_price, take) in enumerate(book.fills):
            self.fills.append(dict(n=n, taker_position=position, maker_position=maker_position, taker=account,
                                   maker=maker, takerKey=self.fill_key(account), makerKey=self.fill_key(maker),
                                   side=side, price=fill_price, qty=take, ms=ms,
                                   cost=SP.cost(self.grid, fill_price)))
        if op == F.OP_LIMIT and out[0] == 0 and out[4]:
            self.placed[position] = ms
        return self.outcome('limit' if op == F.OP_LIMIT else 'cancel', out)

    def check_position(self, position):
        if self.book.pos != position:
            raise RuntimeError(f'reader position {self.book.pos} differs from the chain position {position}')

    @staticmethod
    def outcome(kind, out, **extra):
        status, reason, fills, filled, rested, notional = out
        return dict(kind=kind, status=status, reason=reason, fills=fills, filled=filled, rested=rested,
                    notional=notional, **extra)

    def resting(self):
        out = []
        for (side, price), level in self.book.levels.items():
            for position, account, remaining in level:
                out.append(dict(position=position, account=account, side=side, price=price, remaining=remaining))
        out.sort(key=lambda r: r['position'])
        return out

    def mark(self):
        return self.fills[-1]['price'] if self.fills else None

    def fill_key(self, slot):
        public = self.authority.root_public(slot)
        if public is None and slot < len(self.genesis_keys):
            public = self.genesis_keys[slot]
        return hashlib.sha256(public).hexdigest() if public and any(public) else None

    def last_cost(self):
        return self.book.last

    def best(self, side):
        return self.book.best(side)

    def live_orders(self):
        return self.book.orders

    def state_words(self, accounts):
        """The replay's state in the spot export's layout (spot_state.words), padded to `accounts` market rows."""
        book = self.book
        transfer = b''
        if self.transfer is not None:
            transfer = SS.encode_transfer(self.transfer, self.market_id, len(book.rows),
                                          [r[SP.QUOTE] for r in book.rows], False, spot=True)
        words = SP.words(self.position, book.total_base, book.total_quote, book.roll, self.grid, book.rows,
                         book.book_order(), accounts, self.authority.words(), transfer)
        return struct.pack(f'<{len(words)}Q', *words)

    @property
    def oracle_totals(self):
        return None

    def credit_words(self):
        return None


# ---- the API's spot shapes ---------------------------------------------------------------------------------------
def price_fields(grid, tick):
    """A tick as people read it: its cost (USDC units a lot) and its price (USDC per AMBA)."""
    c = SP.cost(grid, tick)
    return {"tick": tick, "cost": str(c), "price": SP.usdc_per_amba(c, grid[2])}


def amount_fields(lots, lot):
    """Lots as AMBA (whole and base units)."""
    return {"lots": lots, "amba": str(lots * lot // SP.AMBA_ATOMS), "ambaUnits": str(lots * lot)}


def grid_view(grid):
    lo, step, lot = grid
    return {"lo": str(lo), "step": str(step), "lot": str(lot), "lotAmba": str(lot // SP.AMBA_ATOMS),
            "ticks": SP.TICKS, "low": SP.usdc_per_amba(lo, lot), "high": SP.usdc_per_amba(lo + SP.T * step, lot),
            "stepPrice": SP.usdc_per_amba(step, lot), "centreTick": SP.CENTRE}


def trade_json(c, f, signature, lot=SP.LOT):
    """A fill as people read it: its price from its own cost (the grid of the term it happened in)."""
    return dict({"signature": signature, "eventIndex": f['n'], "slot": f['taker_position'], "ts": f['ms'] // 1000,
                 "tsMs": f['ms'], "side": "buy" if f['side'] == 0 else "sell", "taker": f"l1-account-{f['taker']}",
                 "maker": f"l1-account-{f['maker']}", "makerSlot": f['maker_position'], "final": True,
                 "takerKey": f.get("takerKey"), "makerKey": f.get("makerKey"),
                 "genesis": f['genesis'], "market": c.key, "quote": str(f['qty'] * f['cost']),
                 "tick": f['price'], "cost": str(f['cost']), "price": SP.usdc_per_amba(f['cost'], lot)},
                **amount_fields(f['qty'], lot))


def order_json(c, r):
    m = c.term.market
    ms = m.placed.get(r['position'])
    return dict({"slot": r['position'], "seq": str(r['position']), "owner": f"l1-account-{r['account']}",
                 "side": "buy" if r['side'] == 0 else "sell", "placedTs": ms // 1000 if ms else None},
                **price_fields(m.grid, r['price']), **amount_fields(r['remaining'], m.grid[2]))


def book_view(c):
    m = c.term.market if c.term else None
    if m is None:
        return {"market": c.key, "spot": True, "slot": 0, "final": True, "bids": [], "asks": [], "orders": []}
    rest = m.resting()
    bids, asks = {}, {}
    for r in rest:
        side = bids if r['side'] == 0 else asks
        side[r['price']] = side.get(r['price'], 0) + r['remaining']

    def levels(items):
        cum, out = 0, []
        for p, lots in items:
            cum += lots
            out.append(dict(price_fields(m.grid, p), **amount_fields(lots, m.grid[2]), cumulativeLots=cum))
        return out
    return {"market": c.key, "spot": True, "slot": m.position, "final": True, "grid": grid_view(m.grid),
            "bids": levels(sorted(bids.items(), reverse=True)), "asks": levels(sorted(asks.items())),
            "orders": [order_json(c, r) for r in rest]}


def newest_grid(c):
    """The grid of the chain's newest opening (between terms): a spot chain's `spot` entry, a unified chain's own
    section's words."""
    m = c.newest_manifest() or {}
    if m.get('unified'):
        sec = next((s for s in m['unified'].get('sections') or () if s['market'] == c.market_id and s['kind'] == 1),
                   None)
        return list(sec['words']) if sec else None
    return m.get('spot', {}).get('grid')


def market_view(api, c):
    """GET /v1/markets/<AMBA>: the spot market as people read it (USDC per AMBA, amounts in AMBA)."""
    import time
    term = c.term
    m = term.market if term else None
    fills = api.fills(c)
    now = int(time.time() * 1000)
    clock = getattr(c.hub, 'spot_clock', {})
    if clock.get('clock', 'host') != 'host':
        import oracle_gateway as OG
        now = 1000 * OG.log_time(clock)
    day_ago = now - 86_400_000
    last = fills[-1] if fills else None
    grid = m.grid if m else newest_grid(c)
    best_bid = m.best(0) if m else None
    best_ask = m.best(1) if m else None
    # 24 hours: the last fill against the last one before then (else the first since), in USDC per AMBA and percent.
    change = change_pct = None
    if last:
        before = next((f for f in reversed(fills) if f['ms'] < day_ago), None) or next(
            (f for f in fills if f['ms'] >= day_ago), None)
        change = SP.usdc_per_amba(last['cost'] - before['cost'], grid[2] if grid else SP.LOT)
        change_pct = f"{(last['cost'] - before['cost']) * 100 / before['cost']:.2f}" if before['cost'] else None
    return {
        "market": c.key, "symbol": c.symbol, "product": c.symbol, "kind": "spot", "spot": True,
        "base": "AMBA", "quote": "USDC", "baseDecimals": 9, "quoteDecimals": 6,
        "label": f"{c.symbol}/USDC L1", "status": "open", "tradable": bool(term and term.open), "closed": False,
        "retired": False, "expiryTs": None,
        "grid": grid_view(grid) if grid else None,
        "lastPrice": SP.usdc_per_amba(last['cost'], grid[2]) if last and grid else (
            SP.usdc_per_amba(m.last_cost(), grid[2]) if m and m.last_cost() and grid else None),
        "lastTradeTs": last['ms'] // 1000 if last else None,
        "bestBid": price_fields(grid, best_bid) if best_bid is not None else None,
        "bestAsk": price_fields(grid, best_ask) if best_ask is not None else None,
        "trades": len(fills), "volumeLots": sum(f['qty'] for f in fills),
        "volumeQuote": str(sum(f['qty'] * f['cost'] for f in fills)),
        "volume24hLots": sum(f['qty'] for f in fills if f['ms'] >= day_ago),
        "change24h": change, "change24hPct": change_pct,
        "liquidity": liquidity(m) if m else None,
        "totals": {"amba": str(m.total('AMBA')) if m else "0", "usdc": str(m.total('USDC')) if m else "0"},
        "droppedAtRoll": m.dropped_at_roll if m else [],
        # The grid roll's input (spot_state.roll_tick): the fills between two accounts since the last roll (a spot
        # chain's: this term's; a unified chain's: since the section's last ROLL import).
        "rollInput": roll_input(m) if m else None,
        "slot": m.position if m else 0, "chainTime": now // 1000,
        "l1": {"viewOnly": False, "service": True, "genesis": term.manifest['genesis'] if term else None,
               "marketId": c.market_id, "term": term.number if term else None,
               "chainId": term.chain.hex() if term else None, "committedPosition": m.position if m else 0,
               "liveOrders": m.live_orders() if m else 0, "verified": term is not None and term.error is None},
        # The operator's market maker (a unified chain's spot house, spot_house.py; contract 21): what the chain holds
        # for it, as its bot quotes from it. None on any other market.
        "house": house_view(api, c, grid),
        # The engine's worm on a unified chain's spot section (docs/worm.md 6.8; the futures
        # markets' `wormVm`, service_api.Api.worm_vm): the bank as this gateway's replies show it, with its section and
        # each owner's AMBA held for it. None on any other market.
        "wormVm": api.worm_vm(c) if getattr(c, 'unified', False) else None,
    }


def house_view(api, c, grid):
    """The spot house as its bot reads it (house_maker.py --reference chain): its account, the committed target and
    sample (USDC atoms a lot, and USDC per AMBA), their bounds (bids at most min, asks at least max), the sample's
    number and time, the breaker, the line, what is drawn and the house's own cash. None without one."""
    credit = getattr(getattr(api, 'hub', None), 'credit', None)
    house = credit.houses.get(c.market_id) if credit is not None else None
    if house is None or grid is None:
        return None
    chain = house.view().get('chain')
    if not chain or not chain['bound']:
        return dict(account=house.account, bound=False)
    target, ref, lot = int(chain['target']), int(chain['ref']), grid[2]
    return dict(account=house.account, bound=True, target=str(target), ref=str(ref),
                targetPrice=SP.usdc_per_amba(target, lot) if target else None,
                refPrice=SP.usdc_per_amba(ref, lot) if ref else None,
                bidAtMost=str(min(target, ref)), askAtLeast=str(max(target, ref)), refN=chain['refN'],
                refT=chain['refT'], frozen=chain['frozen'], line=chain['line'], drawn=chain['drawn'],
                cash=chain['cash'], usdc=chain['usdc'], amba=chain['amba'], freeUsdc=chain['freeUsdc'],
                freeAmba=chain['freeAmba'], settings=house.view()['settings'])


def roll_input(m):
    lots, ticks = (int(x) for x in m.roll_input()) if hasattr(m, 'roll_input') else (int(x) for x in m.book.roll)
    return {"lots": lots, "lotTicks": str(ticks), "tick": SP.roll_tick((lots, ticks)),
            "rolls": getattr(m, 'rolls', lambda: None)()}


def liquidity(m, near_bps=200):
    """What the book holds: every bid's USDC (lots x its cost) and every ask's AMBA (lots x LOT), and the part within
    `near_bps` of the mid (between the best bid and ask; 2% by default), in base units."""
    lo, step, lot = m.grid
    bid, ask = m.best(0), m.best(1)
    mid = (SP.cost(m.grid, bid) + SP.cost(m.grid, ask)) / 2 if bid is not None and ask is not None else None
    out = dict(bidsUsdc=0, asksAmba=0, bidsUsdcNear=0, asksAmbaNear=0)
    for r in m.resting():
        c = SP.cost(m.grid, r['price'])
        near = mid is not None and abs(c - mid) * 10_000 <= near_bps * mid
        if r['side'] == 0:
            out['bidsUsdc'] += r['remaining'] * c
            out['bidsUsdcNear'] += r['remaining'] * c if near else 0
        else:
            out['asksAmba'] += r['remaining'] * lot
            out['asksAmbaNear'] += r['remaining'] * lot if near else 0
    return dict({k: str(v) for k, v in out.items()}, nearPct=f'{near_bps / 100:g}',
                mid=SP.usdc_per_amba(int(mid), lot) if mid is not None else None)


def account_view(c, account):
    """One account's spot balances and orders (both assets: held, free, received, sent)."""
    m = c.term.market
    rest = [r for r in m.resting() if r['account'] == account]

    def asset(name):
        received, sent = m.counters(account, name)
        return {"held": str(m.held(account, name)), "free": str(m.free(account, name)), "received": str(received),
                "sent": str(sent)}
    return {"market": c.key, "symbol": c.symbol, "kind": "spot", "tradable": bool(c.term.open),
            "amba": asset('AMBA'), "usdc": asset('USDC'),
            "orders": [order_json(c, r) for r in rest],
            "droppedAtRoll": [o for o in m.dropped_at_roll if o['account'] == account],
            "committedPosition": m.position}
