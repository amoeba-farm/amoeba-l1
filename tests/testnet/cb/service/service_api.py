"""The HTTP API's logic (service.py; tensor-view's /v1 shapes plus the order, relay, bridge, oracle and credit routes):
class Api, which reads the markets' replays and sends through their chains. service_http.py routes requests to it.

Part of service.py, which imports every name here and re-exports it (`import service` keeps working).
"""
import hashlib
from decimal import Decimal
import json
import os
import struct
import threading
import time

from service_wire import (APPLIED, KEY, MALFORMED, OP_WITHDRAW, OP_WORM_STAKE, OP_WORM_UNSTAKE, OPEN, parse_request,
                          weight_quorum, WORM_CONTROL,
                          WORM_REFUSED, WORM_REGISTER, WORM_UPLOAD_PART, WORM_VM_REFUSALS)
import range_book as RB
import fixture as F
import genesis as G
import bridge as B
import bridge_validators as BV  # pinned/bundle/driver: the bridge run by the validators
import shared_usdc as USDC
import usdc_slim  # this folder: slim term records for the browser
import oracle_gateway as OG  # this folder: the oracle services beside the validators, settlement
import weekly as WK
import service_spot as SPOT  # this folder: the AMBA/USDC spot market's replay and shapes
from service_guard import guard_of, Refused as GuardRefused  # this folder: gateway admission limits
import spot_state as SP  # pinned/bundle/driver: the spot market's grid and prices


# ---- HTTP: tensor-view's shapes (crates/tensor-view/src/api.rs), filled from the readers -------------------------
# Values on each market's scale (Chain.scale, oracle_gateway.Scale of its terms): at genesis.TERMS a tick p is the index
# value p x 0.2 and a premium p x 2,000 USDC atoms a lot ($0.01 a lot a point, as on the Solana site); the orders the
# chain takes (POST /v1/l1/orders, the relay's requests) are in ticks, 0..GRID.
GRID = 1023
# A market with no oracle (no --oracle) has no definition: the placeholder 2100-01-01 stands for "no expiry". With the
# oracle, the expiry is the market's definition's (oracle_gateway.definitions).
NO_EXPIRY_TS = 4_102_444_800


def expiry_of(c):
    return c.oracle.d['expiry'] if getattr(c, 'oracle', None) is not None else NO_EXPIRY_TS


def range_fields(c):
    if getattr(c, 'spot', False):
        return {}
    if not c.term:
        return {'ranges': True} if getattr(c, 'ranges', False) else {}
    capped = c.term.manifest.get('capped')
    if capped is None:
        return {}
    return dict(ranges=True, rangeTerms=dict(sigma=capped['sigma'], spreadBps=capped['spread_bps'],
                                            pool=capped.get('pool')))


def bounds(scale, lo=0, hi=GRID):
    return dict(lo=lo, hi=hi, loValue=scale.value(lo), hiValue=scale.value(hi))


def owner_of(account):
    return f'l1-account-{account}'


def product_id(symbol):
    return symbol.encode().ljust(32, b'\0').hex()


def product_of(c):
    """The product a market chain trades (RAMX for both RAMX and RAMX-27Q1: service.market_name)."""
    return getattr(c, 'product', None) or c.symbol


def label_of(c):
    """A market's label: its contract's quarter as Solana listed it ("RAMX Q4 26", "RAMX Q1 27"); without an oracle
    (no expiry) "<SYMBOL> L1" as before."""
    if getattr(c, 'oracle', None) is None:
        return f"{c.symbol} L1"
    if getattr(c, 'weekly', False):
        return WK.label(c.oracle.d['expiry'])
    return OG.quarter_label(product_of(c), c.oracle.d['expiry'])


def quarter_of(c):
    """The quarter a market's contract settles in ('2027-Q1'), or None without an oracle."""
    if getattr(c, 'weekly', False):
        return None
    return OG.contract_quarter(c.oracle.d['expiry']) if getattr(c, 'oracle', None) is not None else None


def open_position_count(book):
    count = sum(bool(row[0]) for row in book.rows)
    if isinstance(book, RB.RangeBook):
        count += sum(bool(lots) for slots in book.claims for _, lots in slots)
    return count


# GET /v1/l1/status: what each earlier term's summary leaves out (its full records), and how many recent oracle
# imports it lists.
EARLIER_TERM_HEAVY = frozenset({'fills', 'link', 'sessions', 'opened', 'service_root', 'marketTransfer', 'worm_vm',
                                'bridge_recipients', 'cursors'})
ORACLE_IMPORTS_SHOWN = 20


class Api:
    # The devnet test faucet's limits (review of 1 December, finding 7: with none, about 18 calls drained the mint
    # authority's 1 SOL): one Get test USDC a wallet a day, and a few a client address an hour. A protection of the
    # faucet's key against a drain, not a limit on the chain.
    FAUCET_WALLET_S = 86_400
    FAUCET_PER_CLIENT, FAUCET_CLIENT_S = 5, 3_600

    # The public views that read Solana (GET /v1/l1/bridge, /v1/l1/bridge/wallet/<wallet>, /v1/l1/backing) are served
    # from a cache this many seconds old at most, one Solana read a view at a time (bridge/carryover/LIVE-BRIDGE.md,
    # blocker 5: every visitor's request read Solana at once, from the gateway's one IP, beside the validators' observers).
    VIEW_CACHE_S = float(os.environ.get('L1SVC_VIEW_CACHE_S', '5'))   # tests that change Solana by hand set 0
    VIEW_CACHE_ROWS = 4096

    def __init__(self, hub, relay_on=False):
        self.hub = hub
        self.relay_on = relay_on or not hub.legacy_signing
        self.faucet_lock = threading.Lock()
        self.view_lock = threading.Lock()
        self.view_rows = {}          # key -> (expires (monotonic), body)
        self.view_gates = {}         # key -> the lock one reader of that view holds while it reads Solana

    def cached_view(self, key, make):
        """make()'s body for this public view, at most VIEW_CACHE_S old; concurrent requests for one view wait for the
        one read in progress. A read that raises is not kept (the next request reads again)."""
        with self.view_lock:
            hit = self.view_rows.get(key)
            if hit and hit[0] > time.monotonic():
                return hit[1]
            gate = self.view_gates.setdefault(key, threading.Lock())
        with gate:
            with self.view_lock:
                hit = self.view_rows.get(key)
                if hit and hit[0] > time.monotonic():
                    return hit[1]
            body = make()
            with self.view_lock:
                if len(self.view_rows) >= self.VIEW_CACHE_ROWS:
                    now = time.monotonic()
                    self.view_rows = {k: v for k, v in self.view_rows.items() if v[0] > now}
                    if len(self.view_rows) >= self.VIEW_CACHE_ROWS:
                        self.view_rows.clear()
                    self.view_gates = {k: g for k, g in self.view_gates.items() if k in self.view_rows or k == key}
                self.view_rows[key] = (time.monotonic() + self.VIEW_CACHE_S, body)
            return body

    @staticmethod
    def fills(c):
        out = [dict(f, term=h['term'], genesis=h['genesis']) for h in c.history for f in h['fills']
               if f.get('market', c.market_id) == c.market_id]    # a unified chain's terms keep every section's fills
        if c.term:
            out += [dict(f, term=c.term.number, genesis=c.term.manifest['genesis']) for f in c.term.market.fills]
        return out

    def spot_window(self, c, query):
        import index_feed
        # The current tape may grow while an old term is read from disk. Capture
        # its length and the query clock together; closed terms are immutable.
        with self.hub.lock:
            if not c.spot or not c.term or c.term.error or c.term.foreign:
                raise ValueError('a verified spot tape is required')
            number, fills = c.term.number, c.term.market.fills
            count = len(fills)
            recent = {h['term']: h for h in c.history}
            now = OG.log_time(getattr(self.hub, 'spot_clock', {}))

        def batches():
            yield (fills[i] for i in range(count - 1, -1, -1))
            for directory in sorted((c.root / 'terms').glob('[0-9]*'), reverse=True):
                if int(directory.name) >= number or not (directory / 'end.json').exists():
                    continue
                previous = recent.get(int(directory.name)) or c.replay_term(directory)
                if previous.get('state', {}).get('replayMatches') is False:
                    raise ValueError(f'spot term {directory.name} closed with a replay mismatch')
                yield reversed(previous['fills'])

        end = min(int(query.get('end', now + 1)), now + 1)
        start = int(query['start']) * 1000 if 'start' in query else None
        quote, lots = index_feed.spot_window(batches(), end * 1000, int(query['window_s']), start)
        return dict(quote=quote, lots=lots, ts=min(end, now))

    @staticmethod
    def signature(c, f):
        return f"{f['genesis'][:8]}-m{c.market_id}-p{f['taker_position']}-f{f['n']}"

    def trade_json(self, c, f):
        if getattr(c, 'spot', False):
            return SPOT.trade_json(c, f, self.signature(c, f))
        sc = c.scale
        return {"signature": self.signature(c, f), "eventIndex": f['n'], "slot": f['taker_position'],
                "ts": f['ms'] // 1000, "tsMs": f['ms'], "side": "buy" if f['side'] == 0 else "sell",
                **bounds(sc, f.get('lo', 0), f.get('hi', GRID)), "lots": f['qty'],
                "premium": str(f['qty'] * f['price'] * f.get('k', sc.k)), "entryValue": sc.value(f['price']), "sources": "orders",
                "taker": owner_of(f['taker']), "maker": owner_of(f['maker']), "makerSlot": f['maker_position'],
                "final": True, "genesis": f['genesis'], "market": c.key}

    @staticmethod
    def order_json(c, r):
        ms = c.term.market.placed.get(r['position']) if c.term else None
        sc = c.scale
        return {"slot": r['position'], "seq": str(r['position']), "owner": owner_of(r['account']),
                "side": "long" if r['side'] == 0 else "short", **bounds(sc, r.get('lo', 0), r.get('hi', GRID)), "lots": r['remaining'], "placedLots": r['remaining'],
                "price": str(r['price'] * sc.k), "entryValue": sc.value(r['price']), "escrow": "0",
                "close": None, "claim": None, "placedTs": ms // 1000 if ms else None}

    @staticmethod
    def source_json(sc, r, full):
        v = {"source": {"kind": "order", "slot": r['position']}, "side": "long" if r['side'] == 0 else "short",
             **bounds(sc, r.get('lo', 0), r.get('hi', GRID)), "lots": r['remaining'],
             "entryValue": sc.value(r['price'])}
        if full:
            v['source']['seq'] = str(r['position'])
            v['owner'] = owner_of(r['account'])
            v['price'] = str(r['price'] * sc.k)
        return v

    @staticmethod
    def resting(c):
        return c.term.market.resting() if c.term else []

    def book(self, c):
        if getattr(c, 'spot', False):
            return SPOT.book_view(c)
        rest = self.resting(c)
        return {"market": c.key, "slot": c.term.market.position if c.term else 0, "final": True,
                "orders": [self.order_json(c, r) for r in rest], "ladders": [],
                "sources": [self.source_json(c.scale, r, True) for r in rest]}

    def book_event(self, c):
        if getattr(c, 'spot', False):
            return SPOT.book_view(c)
        return {"market": c.key, "slot": c.term.market.position if c.term else 0,
                "sources": [self.source_json(c.scale, r, False) for r in self.resting(c)]}

    def depth(self, c, lo, hi):
        if getattr(c, 'spot', False):
            view = SPOT.book_view(c)
            return {"lo": lo, "hi": hi, "spot": True, "asks": view['asks'], "bids": view['bids']}
        sc = c.scale
        asks, bids = {}, {}
        if (lo, hi) == RB.FULL or range_fields(c):
            # Every range crosses the same price-time book.
            for r in self.resting(c):
                side = bids if r['side'] == 0 else asks
                side[r['price']] = side.get(r['price'], 0) + r['remaining']

        def levels(items):
            cum, out = 0, []
            for p, lots in items:
                cum += lots
                out.append({"premium": str(p * sc.k), "entryValue": sc.value(p), "lots": lots, "cumulativeLots": cum})
            return out
        return {"lo": lo, "hi": hi, "loValue": sc.value(lo), "hiValue": sc.value(hi),
                "asks": levels(sorted(asks.items())), "bids": levels(sorted(bids.items(), reverse=True))}

    def market_view(self, c):
        if getattr(c, 'spot', False):
            return SPOT.market_view(self, c)
        sc = c.scale
        fills = self.fills(c)
        now = int(time.time() * 1000)
        if getattr(c, 'weekly', False):
            now = 1000 * OG.log_time(c.oracle.d)
        day_ago = now - 86_400_000
        last = fills[-1] if fills else None
        change = None
        if last:
            before = next((f for f in reversed(fills) if f['ms'] < day_ago), None) or next(
                (f for f in fills if f['ms'] >= day_ago), None)
            change = sc.value(last['price'] - (before or last)['price'])
        term = c.term
        start_s = term.started_ms // 1000 if term else 0
        o = OG.market_fields(c)                  # the definition, the chain's settlement record, the oracle
        expiry, phase = expiry_of(c), o['phase']
        # A quarter's market listed ahead of its quarter: its board is open, its orders wait (409 tradingOpensAt).
        opens = OG.trading_opens(c.oracle.d) if getattr(c, 'oracle', None) else None
        weekly = WK.fields(c)
        return {
            "market": c.key, "symbol": c.symbol, "product": product_of(c), "productId": product_id(product_of(c)),
            "quarter": quarter_of(c), "expiryTs": expiry, **range_fields(c),
            "label": label_of(c), "status": phase,
            "tradable": bool(term and term.open) and phase == 'open' and opens is None and not weekly.get('settlingGap'), "tradingOpensAt": opens,
            "closed": phase != 'open',
            "retired": False, "period": f"l1-{c.symbol.lower()}-{expiry}",
            "periodState": {"status": o['periodStatus'] or "live", "plannedListingTs": o['listingTs'] or start_s,
                            "effectiveListingTs": o['listingTs'] or start_s, "expiryTs": expiry,
                            "valueDecimals": o['valueDecimals'], "settlementValue": o['settlementValue']},
            # The market's scale (oracle_gateway.Scale of its terms): at [0, 200000, 2000] a grid step (a tick) is 0.2
            # index points, k 2,000 USDC atoms a lot a tick, $0.01 a lot a point.
            "vault": "", "grid": GRID, "k": str(sc.k), "stepValue": sc.value(1), "valueDecimals": sc.decimals,
            "lotUsdPerPoint": sc.usd_per_point(),
            # The listing's reference (the board's base) and the oracle index {value, ts} on that scale (the Solana
            # views' shape); the oracle's own value, its tick and time in "oracleIndex" (oracle_gateway.market_fields).
            "referenceValue": o['referenceValue'],
            "index": o['index'],
            "oracleIndex": o['oracleIndex'],
            "lastEntryValue": sc.value(last['price']) if last else None,
            "lastTradeTs": last['ms'] // 1000 if last else None,
            "settlementValue": o['settlementValue'], "settlementSource": o['settlementSource'],
            "trades": len(fills), "volumeLots": sum(f['qty'] for f in fills),
            "volumePremium": str(sum(f['qty'] * f['price'] * f.get('k', sc.k) for f in fills)),
            "backing": "0", "reserved": "0", "custody": "0",
            "claimsOpen": open_position_count(term.market.book) if term else 0,
            "volume24hLots": sum(f['qty'] for f in fills if f['ms'] >= day_ago), "change24hValue": change,
            "suggestion": {"sigmaValue": "0", "lowValue": "0", "highValue": sc.value(GRID), "lo": 0, "hi": GRID,
                           "centerValue": sc.value(last['price']) if last else "0", "vol": "0",
                           "source": "l1-full-range"},
            "maker": None, "pool": None, "credit": self.hub.credit.market(c) if self.hub.credit else None,
            # The oracle mark the replay holds (mark_feed.py: the house worm's reference without a two-sided book).
            "oracleMark": OG.oracle_mark(term.market) if term else None,
            "slot": term.market.position if term else 0, "chainTime": now // 1000,
            "l1": {"viewOnly": False, "service": True, "genesis": term.manifest['genesis'] if term else None,
                   "marketId": c.market_id, "term": term.number if term else None,
                   "chainId": term.chain.hex() if term else None,
                   "committedPosition": term.market.position if term else 0, "tentativePosition": None,
                   "liveOrders": term.market.book.orders if term else 0, "verified": term is not None and term.error is None,
                   "settlement": o['settlement'], **range_fields(c)},
            # Worm VM v2 (a VM-on market; null on any other): the bank as this gateway's replies show it.
            "wormVm": self.worm_vm(c),
            **weekly,
        }

    @staticmethod
    def worm_vm(c):
        """A VM-on market's Worm VM v2 bank as this gateway's reply stream shows it (service_market.WormVm.view: worms
        with owner, sub-account, stake and status; owners' worm-stake funds; allocations; the v2 rows committed and
        refused here), with this term's v2 counters; None for a market with no v2 opening and no v2 row. Read-only.
        Hub lock held (the HTTP handler's)."""
        term = c.term
        if term is None:
            return {"vm": True, "term": None} if getattr(c, 'worm_vm_spec', None) else None
        vm = c.worm_vm_model(term)
        if vm is None:
            return None
        return dict(vm.view(term.market.position), term=term.number,
                    unproven=term.vm_unproven, mismatchedAfterTicks=term.vm_mismatches,
                    firstMismatchAfterTicks=term.vm_first_mismatch, leaderRowsPassed=term.vm_passed)

    def account(self, who):
        markets = []
        account = None
        if who.startswith('l1-account-'):
            try:
                account = int(who[len('l1-account-'):])
            except ValueError:
                account = None
        for c in self.hub.markets():
            if account is None or not 0 <= account < G.ACCOUNTS or not c.term:
                continue
            if getattr(c, 'spot', False):
                markets.append(SPOT.account_view(c, account))     # both assets, held and free, and its orders
                continue
            m = c.term.market
            sc = c.scale
            net, collateral = m.book.rows[account][:2]
            free = m.book.free(account)
            rest = [r for r in m.resting() if r['account'] == account]
            claims = []
            received, sent = m.book.rows[account][3], m.book.rows[account][2]
            funded = c.allocation + received - sent          # what the account put into this market
            positions = [(account, 0, net)] if net else []
            if isinstance(m.book, RB.RangeBook):
                positions = [(slot, pad, qty) for slot, (pad, qty) in enumerate(m.book.claims[account]) if qty]
                if net:
                    positions.append((len(m.book.claims[account]), 0, net))
            for slot, pad, qty in positions:
                entry = None
                if len(positions) == 1 and pad == 0:
                    entry_ticks = abs(collateral - funded) / (m.book.k * abs(qty))
                    entry = OG.decimal_text(Decimal(f'{entry_ticks:.4f}') * sc.step)
                claims.append({"slot": slot, "seq": "0", "side": "long" if qty > 0 else "short",
                               **bounds(sc, *RB.range_of(pad)), "lots": abs(qty), "cost": "0", "reserved": "0",
                               "entryValue": entry, "entryMeaningful": entry is not None, "openedTs": None,
                               "maxPayout": "0", "payoutAtIndex": None, "pnlAtIndex": None, "exit": None})
            phase = OG.PHASES[(m.settlement or {}).get('phase', 0)]
            payout = getattr(m, 'payouts', {}).get(account)
            # The credit owner's row holds its cash plus the line (docs/markets.md).
            line = m.book.credit_limit if account == m.book.credit_owner else 0
            markets.append({
                "market": c.key, "symbol": c.symbol, "product": product_of(c), "label": label_of(c),
                "expiryTs": expiry_of(c), "status": phase,
                "tradable": bool(c.term.open) and phase == 'open' and not self.not_trading(c), "retired": False,
                "markValue": sc.value(m.mark()) if m.mark() is not None else None,
                # free: USDC atoms no order holds (the cash units: 1 a USDC atom). paidOut: what the settlement paid
                # this account (net x per lot, in collateral units; negative: it paid).
                "trader": {"slot": account, "free": str(free), "reserved": "0",
                           "paidOut": str(payout or 0)},
                "orders": [self.order_json(c, r) for r in rest], "claims": claims, "ladder": None, "lp": None,
                # cashTicks: collateral against what the account put in, in units of k (a tick a lot: $0.002 at k 2,000).
                "l1": {"netLots": net, "cashTicks": (collateral - funded) // m.book.k,
                       "collateral": str(collateral), "free": str(free), "received": str(received),
                       "sent": str(sent), "committedPosition": m.position,
                       "settlementPayout": str(payout) if payout is not None else None,
                       "credit": ({"limit": str(line), "cash": str(collateral - line),
                                   "freeCash": str(free - line)} if account == m.book.credit_owner else None)},
            })
        out = {"owner": who, "usdc": "0", "usdcAta": "", "usdcAtaExists": False, "markets": markets}
        if self.hub.bridge and account is not None and 0 <= account < G.ACCOUNTS:
            out['bridge'] = self.hub.bridge.account_view(account)
        if self.hub.credit is not None and account is not None and 0 <= account < G.ACCOUNTS:
            # The account's AMBA in the credit pool (its free balance and stake), by its root key hash.
            out['amba'] = self.account_stake(owner_of(account))
        return out

    def gateway_limits(self, c):
        """The market's gatewayLimits view (service_guard.py), or None: a fault there never fails the status."""
        try:
            with self.hub.lock:
                return guard_of(c).view(c)
        except Exception as error:      # noqa: BLE001
            c.log('gateway-limit-error', error=repr(error), where='status')
            return None

    def market_status(self, c):
        term = c.term
        return {"id": c.market_id, "symbol": c.symbol, "market": c.key, **range_fields(c), "term": term.number if term else None,
                "genesis": term.manifest['genesis'] if term else None, "termOpen": bool(term and term.open),
                "halted": c.halted,
                "devices": c.devices,
                "committed": {"position": term.market.position if term else 0,
                              "ranges": term.highest_range + 1 if term else 0,
                              "rangeCapacity": term.total_ranges if term else 0,
                              "rangeRing": c.ring or None,
                              "rangesTracked": len(term.ranges) if term else 0,
                              "busyRefusals": term.busy if term else 0,  # TC/api-busy/v1 this term (resent)
                              "fills": len(term.market.fills) if term else 0},
                # The chain's per-term budgets as the gateway admits into them (service_guard.py; market-wide only).
                "gatewayLimits": self.gateway_limits(c),
                # Validators sitting this term out (no hot-key grant: their key holder lost the key the previous term
                # named); the term ends by itself once their holders are back (rejoin-rollover). watch.py alerts.
                "sitOut": list(term.absent) if term else [],
                "rejoinPending": bool(term and term.absent and not term.rejoin),
                # Each validator's background writers (vote file, body archive): disk errors and losses, never fatal
                # (docs/runtime.md); watch.py alerts on them.
                "backgroundDisk": c.disk_view(),
                "liveOrders": term.market.book.orders if term else 0,
                "openPositions": open_position_count(term.market.book) if term else 0,
                "verified": bool(term and not term.error and not c.halted),
                # Committed = the four validators' COMMIT, which every reply follows; the gateway sees
                # no validator's own state, so none is listed.
                "live": bool(term and term.open), "validators": [],
                "worm": dict(getattr(term.market, 'worm_counts', {})) if term else {},
                "crossCheck": {"replayedAgainstChainOutcomes": term.market.applied if term else 0,
                               "mismatched": term.mismatches if term else 0,
                               "firstMismatch": term.error if term else None,
                               # Open clients: other clients' positions the replay skipped (it never sees them).
                               "otherClientsPositions": term.foreign if term else 0,
                               # What holds the replay (Chain.commit_state): its position, the replies queued behind
                               # it, the oldest request with no reply, a row of ours before them (ownFloor).
                               "commitQueue": c.commit_state() if term and hasattr(c, 'commit_state') else None,
                               # Worm VM v2: the first applied TICK or SLOT (from there the replay's book lacks the
                               # worms' orders), and outcome differences after it, counted apart from `mismatched`.
                               "wormVm": ({"bookReplayedBefore": term.market.worm_vm.book_from,
                                           "mismatched": term.vm_mismatches, "firstMismatch": term.vm_first_mismatch,
                                           "unproven": term.vm_unproven}
                                          if term and term.market.worm_vm is not None else None),
                               # The last term end: source chain (four identical validator exports), recovered
                               # (a quorum by weight of identical exports after a term that did not end cleanly),
                               # opening (nothing executed) or none (halted: they differed, or no quorum).
                               "termEnd": c.last_state},
                "certificates": self.certificate_status(c),
                "carry": "positions" if c.carry_positions else "settled at the last trade price",
                "oracle": self.oracle_summary(c),
                "testFaucet": c.test_faucet,
                "openClients": c.open_clients,
                # The last ten terms' summaries. A term's full opening and end records (its link, sessions, opened keys,
                # sections) stay out: at about 100 KB a term they made this status several MB, which the site's 1 s
                # cache refreshed over a host uplink of a few hundred KB/s.
                "earlierTerms": [{k: v for k, v in h.items() if k not in EARLIER_TERM_HEAVY} for h in c.history[-10:]]}

    @staticmethod
    def oracle_summary(c):
        if c.oracle is None:
            return None
        o, view = OG.market_fields(c), c.oracle.view()
        return {"expiryTs": o['expiryTs'], "phase": o['phase'], "settlement": o['settlement'],
                "liveValue": o['liveValue'], "liveTick": o['liveTick'], "index": o['indexValue'],
                "scenario": view['scenario'], "feed": view['feed'], "period": view['period'], "agreed": view['agreed'],
                "imports": view['imports'][-ORACLE_IMPORTS_SHOWN:], "errors": view['errors']}

    def oracle(self, q):
        """GET /v1/l1/oracle[?market=]: each market's definition, its services' state (lists, acceptance, the rows they
        derived, the imports they saw and whether they agree), the chain's settlement record."""
        out = []
        for c in self.hub.chains:
            if q.get('market') and q['market'] not in (c.key, c.symbol):
                continue
            out.append(dict(market=c.key, symbol=c.symbol, **(c.oracle.view() if c.oracle else {"oracle": None}),
                            settlement=c.term.market.settlement if c.term else None))
        return 200, {"markets": out}

    # -- users' own oracle calls (oracle_gateway.py; tensor/model/src/user.rs) --
    def user_oracle(self, q):
        c = self.chain_of(q)
        if c.oracle is None:
            raise LookupError(f'{c.key} runs no oracle (--oracle)')
        return c

    def oracle_encode(self, body):
        """POST /v1/l1/oracle/encode {market, account, call|stake}: a user's request (JSON, tensor_model::user_json)
        as bytes on this chain, with the digest the user's call note carries. AMBA from the credit pool into the
        market's staking list, {market, account, poolIn: {amount}}: what the account's root signs for it
        (credit_gateway.stake_message, action oracleIn), then sent to POST /v1/stake. Back out to the pool is a user's
        call: {stake: {ToPool: {amount}}}."""
        try:
            c = self.user_oracle(body)
        except LookupError as e:
            return 404, {"error": str(e)}
        if 'poolIn' in body:
            if self.hub.credit is None:
                return 404, {"error": "no credit pool behind this gateway (--credit)"}
            if c.oracle.board_locked():
                return 400, {"error": f"{c.symbol}'s board is the house's locked bootstrap: AMBA backs heads from the "
                                      "next quarter's board"}
            pool_in = body['poolIn'] if isinstance(body['poolIn'], dict) else {}
            return self.hub.credit.oracle_in_message(dict(account=body.get('account'), market=c.symbol,
                                                          amount=pool_in.get('amount', 0), chain=body.get('chain')))
        return c.oracle.encode(body)

    def oracle_submit(self, body):
        """POST /v1/l1/oracle/calls {market, request, pieces}: a user's call (its bytes and the four call note pieces
        their session signed), relayed; the reply once every piece committed."""
        try:
            c = self.user_oracle(body)
        except LookupError as e:
            return 404, {"error": str(e)}
        with self.hub.lock:
            if not (c.term and c.term.open):
                return 503, {"error": "the chain is between terms; try again in a moment"}
        return c.oracle.submit_call(body, lambda pend: self.finish(c, pend, pend.account))

    def oracle_calls(self, q):
        """GET /v1/l1/oracle/calls?market=[&account=]: users' calls (each one's state: noted, submitted, applied or
        refused with the lists' reason), the product's heads and claims, the users' cash and stake."""
        try:
            c = self.user_oracle(q)
        except LookupError as e:
            return 404, {"error": str(e)}
        who = q.get('account')
        account = None if who in (None, '') else int(str(who).removeprefix('l1-account-'))
        out = c.oracle.user_view(account)
        credit = self.hub.credit
        if credit is not None and account is not None:
            # The account's AMBA in the credit pool beside its staking-list AMBA (users.accounts): free there, and
            # what it moved to staking lists (oracleIn) and got back (ToPool).
            pid = credit.account_id(c, account)
            mine = credit.account(pid) if pid else None
            out = dict(out, pool={k: mine[k] for k in ('id', 'amba', 'toOracle', 'fromOracle', 'signedEvents')}
                       if mine else None)
        return 200, out

    @staticmethod
    def certificate_status(c):
        """Result certificates (decision 3) in the open term: replies count as committed only with one."""
        term = c.term
        if not c.certificates:
            return {"required": False}
        if term is None:
            return {"required": True}
        last = term.certs[max(term.certs)] if term.certs else None
        return {"required": True, "quorum": (f"weight {weight_quorum(term.cert_weights)} of {sum(term.cert_weights)} "
                           f"(weights {term.cert_weights})" if term.cert_weights else None), "chainId": term.chain_id.hex(),
                "hotKeys": term.cert_keys is not None,
                "certifiedRanges": len(term.certs),
                "uncertifiedRanges": sorted(k for k, r in term.ranges.items() if r['ids'] and k not in term.certs)[:20],
                "heldReplies": sum(len(h) for h in term.held.values()),
                "refused": dict(term.cert_refused), "lastRefusal": term.cert_last_refusal,
                "signedBy": term.cert_signed,
                "last": {k: last[k] for k in ('range', 'position', 'signers', 'stateRoot', 'receiptRoot')} if last else None,
                "rowProofs": ({"required": True, "proven": term.proven,
                               "heldForProof": sum(1 for k, h in term.held.items() if k in term.certs for _ in h),
                               "refused": dict(term.proof_refused), "lastRefusal": term.proof_last_refusal}
                              if c.row_proofs else {"required": False})}

    def status(self):
        first = self.hub.chains[0].term if self.hub.chains else None
        return {
            "viewOnly": False, "service": True, "ranges": any(range_fields(c) for c in self.hub.chains),
            "reader": "the service gateway: each market chain's one client; it replays every applied request in chain "
                      "position order with the independent book (traffic/oracle.py) and checks the chain's own outcome "
                      "for each. It does not order, match, sign a vote or vote.",
            "genesis": first.manifest['genesis'] if first else None, "term": first.number if first else None,
            "termOpen": all(c.term and c.term.open for c in self.hub.chains), "backend": "udp-bridge-4x3090",
            "markets": [self.market_status(c) for c in self.hub.chains],
            "events": self.hub.events[-40:], "nowMs": int(time.time() * 1000),
            "conventions": {"order": "limit prices and range endpoints are ticks (0..1023); omitted endpoints cover the full grid",
                            "terms": "a term holds up to rangeCapacity ranges; the next opens with the chain's state "
                                     "as it was: every account's collateral and position, the resting orders (their "
                                     "positions and priority), root nonces, sessions and nonce windows; requests sign "
                                     "the chain id (l1.markets[].chainId), the same in every term"},
        }

    def config(self):
        first = self.hub.chains[0].term if self.hub.chains else None
        shared = getattr(self.hub, "shared", None)
        capability = shared.capability() if shared else None
        return {"cluster": "amoeba-l1", "rpcUrl": None, "programs": {"oracle": OG.config_programs(self.hub) or "",
                                                                   "futures": None}, "usdcMint": "",
                "usdcDecimals": 6, "sponsor": "",
                "l1": {"viewOnly": False, "service": True, "genesis": first.manifest['genesis'] if first else None,
                       "ranges": any(range_fields(c) for c in self.hub.chains),
                       "profile": "term-service", "backend": "udp-bridge-4x3090",
                       "bridge": ({"cluster": getattr(self.hub.bridge.source, 'describe', lambda: {"cluster": "fake"})()['cluster'],
                                   # The test faucet runs on devnet only (Api.faucet refuses any other cluster).
                                   "faucet": hasattr(self.hub.bridge.source, 'faucet')
                                             and getattr(self.hub.bridge.source, 'cluster', None) == 'devnet',
                                   "mode": getattr(self.hub.bridge, 'mode', 'gateway'),
                                   **({"sharedUsdc": capability} if capability else {})} if self.hub.bridge else None),
                       # chainId: the id every request of the market chain signs (its first term's genesis id;
                       # docs/runtime.md), the same in every term.
                       "markets": [{"id": c.key, "marketId": c.market_id, "symbol": c.symbol,
                                    "product": product_of(c), "quarter": quarter_of(c), "label": label_of(c),
                                    "chainId": c.term.chain.hex() if c.term else None, "expiryTs": expiry_of(c),
                                    "oracle": c.oracle is not None, **range_fields(c),
                                    **({"kind": "spot", "base": "AMBA", "quote": "USDC",
                                        "expiryTs": None, "label": f"{c.symbol}/USDC L1"}
                                       if getattr(c, 'spot', False) else {}), **WK.fields(c)} for c in self.hub.markets()],
                       # A unified chain (service_unified.py): its one chain id, which every request of every one of
                       # its markets signs.
                       **({"chainId": next(c.term.chain.hex() for c in self.hub.chains if getattr(c, 'unified', False)
                                           and c.term is not None)}
                          if any(getattr(c, 'unified', False) and c.term is not None for c in self.hub.chains) else {}),
                       # The browser signs its own requests and sends them through /v1/l1/submit.
                       "relay": self.relay_on,
                       "accounts": sorted({owner_of(a) for a in self.hub.accounts.values()})}}

    def candles(self, c, resolution, start, end):
        """Candles of the fills' entries as index values (the Solana views' numbers), their lots; a spot market's in
        USDC per AMBA from each fill's own cost."""
        if getattr(c, 'spot', False):
            return self.spot_candles(c, resolution, start, end)
        sc = c.scale
        end = end or int(time.time())
        start = start or end - 500 * resolution
        buckets = {}
        for f in self.fills(c):
            t = f['ms'] // 1000
            if t < start or t > end:
                continue
            b = t // resolution * resolution
            e = buckets.setdefault(b, [f['price']] * 4 + [0])
            e[1], e[2], e[3], e[4] = max(e[1], f['price']), min(e[2], f['price']), f['price'], e[4] + f['qty']
        return {"resolution": resolution, "candles": [{"t": t, "o": sc.number(o), "h": sc.number(h), "l": sc.number(l),
                                                      "c": sc.number(cl), "v": v}
                                                     for t, (o, h, l, cl, v) in sorted(buckets.items())]}

    def spot_candles(self, c, resolution, start, end):
        end = end or int(time.time())
        start = start or end - 500 * resolution
        buckets = {}
        for f in self.fills(c):
            t = f['ms'] // 1000
            if t < start or t > end:
                continue
            b = t // resolution * resolution
            e = buckets.setdefault(b, [f['cost']] * 4 + [0])
            e[1], e[2], e[3], e[4] = max(e[1], f['cost']), min(e[2], f['cost']), f['cost'], e[4] + f['qty']
        return {"resolution": resolution, "spot": True,
                "candles": [{"t": t, "o": SP.usdc_per_amba(o), "h": SP.usdc_per_amba(h), "l": SP.usdc_per_amba(l),
                             "c": SP.usdc_per_amba(cl), "v": v} for t, (o, h, l, cl, v) in sorted(buckets.items())]}

    # -- actions --
    def chain_of(self, body):
        c = self.hub.chain(body.get('market')) if body.get('market') else self.hub.chains[0]
        if c is None:
            raise ValueError(f"unknown market; one of {[c.key for c in self.hub.chains]}")
        return c

    def not_trading(self, c):
        """Why `c` takes no order yet (a quarter's market listed ahead: its board is open, its trading opens with the
        quarter), or None."""
        d = c.oracle.d if getattr(c, 'oracle', None) else None
        opens = OG.trading_opens(d) if d else None
        if getattr(c, 'weekly', False) and WK.in_gap(c, OG.log_time(d)):
            return dict(error='AMBA weekly is settling', **WK.fields(c))
        if opens is None:
            return None
        return {"error": f"{c.symbol}: trading opens at the quarter's start; its oracle board (heads, sources, "
                         "claims) is open now", "tradingOpensAt": opens}

    def place(self, body):
        c = self.chain_of(body)
        if self.not_trading(c):
            return 409, self.not_trading(c)
        account = self.resolve_account(body)
        side = {'buy': 0, 'long': 0, 'sell': 1, 'short': 1}.get(str(body.get('side')).lower())
        price, lots = int(body.get('price', -1)), int(body.get('lots', 0))
        if side is None or not 0 <= price <= GRID or lots <= 0:
            return 400, {"error": "side buy|sell, price 0..1023 (ticks), lots > 0"}
        try:
            lo, hi = body.get('lo', 0), body.get('hi', GRID)
            pad = RB.range_pad(int(lo) if isinstance(lo, str) else lo, int(hi) if isinstance(hi, str) else hi)
        except ValueError as error:
            return 400, {"error": str(error)}
        if pad and not range_fields(c):
            return 400, {"error": "this market does not support capped ranges"}
        # The session first: an order is signed with the account's gateway session, which a first-use grant makes
        # (its id is the root nonce it takes; signed before it, the order named session 0: UNKNOWN_SESSION).
        c.ensure_session(account)
        with self.hub.lock:
            if not (c.term and c.term.open):
                return 503, {"error": "the chain is between terms; try again in a moment"}
            request = c.trade(account, F.OP_LIMIT, side, price, lots, pad=pad)
        return self.finish(c, c.submit(account, request, 'limit'), account)

    def cancel(self, body):
        c = self.chain_of(body)
        account = self.resolve_account(body)
        slot = int(body.get('slot', 0))
        c.ensure_session(account)
        with self.hub.lock:
            if not (c.term and c.term.open):
                return 503, {"error": "the chain is between terms; try again in a moment"}
            order = next((r for r in c.term.market.resting() if r['position'] == slot), None)
            if order is None or order['account'] != account:
                return 404, {"error": "no resting order of this account at that slot"}
            request = c.trade(account, F.OP_CANCEL, order['side'], order['price'], 0, slot)
        return self.finish(c, c.submit(account, request, 'cancel'), account)

    def worm_stake(self, body):
        """TEST (--legacy-signing) POST /v1/l1/worm/stake {market, account | owner, amount, unstake}: the gateway signs
        the account's CASH 15 STAKE (16 UNSTAKE with `unstake`) of `amount` AMBA atoms with the root it holds, on a
        unified chain with the engine's worm (the stand-in's rehearsal, test_spot_worm_standin.sh). Elsewhere a client
        signs its own and sends it to /v1/l1/submit."""
        c = self.chain_of(body)
        account = self.resolve_account(body)
        amount = int(body.get('amount', 0))
        if amount <= 0:
            return 400, {"error": "amount > 0 (AMBA atoms)"}
        if not (getattr(c, 'unified', False) and (getattr(c, 'worm_vm_spec', None) or
                                                   (c.term and c.term.manifest.get('worm_vm')))):
            return 400, dict(error='STAKE and UNSTAKE are a unified chain\'s with the engine\'s worm', code='no-worm-vm')
        op = OP_WORM_UNSTAKE if body.get('unstake') else OP_WORM_STAKE
        with self.hub.lock:
            if not (c.term and c.term.open):
                return 503, {"error": "the chain is between terms; try again in a moment"}
            request = c.worm_stake(account, op, amount)
        return self.finish(c, c._submit(account, request, 'cash-stake'), account)

    def relay(self, body):
        """POST /v1/l1/submit {market, request: hex} (docs/transactions.md): a request its author
        signed (or a KEY part, unsigned), checked for framing only (parse_request) and passed to the chain as it is;
        its reply once the chain answered: the order routes' reply plus `identity` (sha256 of the request), 200
        committed, 409 refused, 202 unanswered. The gateway signs nothing here."""
        c = self.chain_of(body)
        request = bytes.fromhex(str(body.get('request', '')))
        r = parse_request(request)
        if r['market'] != c.market_id:
            return 400, {"error": f"the request names market {r['market']}; {c.key} is market {c.market_id}"}
        if (r['kind'] == F.TRADE and request[F.HEADER_BYTES + 1] == F.OP_LIMIT and
                F.TRADE_BODY.unpack_from(request, F.HEADER_BYTES)[8] and not range_fields(c)):
            return 400, {"error": "this market does not support capped ranges"}
        if not 0 <= r['account'] < G.ACCOUNTS:
            return 400, {"error": "no such account slot"}
        refusal = self.worm_route_refusal(c, r, request)
        if refusal is not None:
            return 400, refusal
        if r['kind'] == F.TRADE and request[F.HEADER_BYTES + 1] == F.OP_LIMIT and self.not_trading(c):
            # A limit order before the quarter (cancels, and the call notes the board's users send as cancels, pass).
            return 409, self.not_trading(c)
        with self.hub.lock:
            if not (c.term and c.term.open):
                return 503, {"error": "the chain is between terms; try again in a moment"}
            source_chain = c.term.chain
        what = 'relay-' + {F.GRANT: 'grant', F.GRANT_KEYED: 'grant', F.REVOKE: 'revoke', F.TRADE: 'trade',
                           F.CASH: 'cash', OPEN: 'open', KEY: 'key', F.SLH_PART: 'slh-part',
                           F.ROOT_CHANGE: 'root-change', F.OPEN_PAIR: 'open', BV.TRANSFER_KIND: 'transfer-in',
                           WORM_UPLOAD_PART: 'worm-part', WORM_REGISTER: 'worm-register',
                           WORM_CONTROL: 'worm-control'}[r['kind']]
        if what == 'relay-transfer-in' or (r['kind'] == F.CASH and request[105] == 12):
            if not (getattr(self.hub, 'shared', None) and self.hub.shared.capability()):
                return 503, dict(error='shared USDC unavailable', code='unavailable')
            if r['kind'] == F.CASH:
                if request[32:64] != source_chain:
                    return 400, dict(error='wrong transfer source chain', code='wrong-chain')
                what = 'relay-transfer-out'
                self.hub.shared.remember_source(request)
        if r['kind'] == KEY:
            with self.hub.lock:
                c.note_key(request)
        try:
            pend = c._submit(r['account'], request, what, client=True)
        except GuardRefused as refused:
            # One of the chain's per-term budgets is at its gateway limit (service_guard.py): not sent.
            return refused.status, dict(refused.body, identity=hashlib.sha256(request).hexdigest())
        status, out = self.finish(c, pend, r['account'])
        return status, dict(out, identity=pend.identity.hex())

    @staticmethod
    def worm_route_refusal(c, r, request):
        """What /v1/l1/submit refuses of the worm routes before sending (None: send it). A unified chain with the
        engine's worm (--unified-worm; docs/worm.md 6.8): kinds 19-21 as on a VM-on
        futures market, the stake by CASH 15 STAKE and 16 UNSTAKE of AMBA (side 1); no FUNDS_OUT (CONTROL op 7: the
        stake is the row's; UNSTAKE, then WITHDRAW). STAKE and UNSTAKE on any other chain, and the v2 kinds on a unified
        chain without the worm, are not requests it takes."""
        unified = getattr(c, 'unified', False)
        worm = bool(getattr(c, 'worm_vm_spec', None)) or bool(c.term and c.term.manifest.get('worm_vm'))
        if r['kind'] == F.CASH and request[F.HEADER_BYTES + 1] in (OP_WORM_STAKE, OP_WORM_UNSTAKE):
            if not (unified and worm):
                return dict(error='STAKE and UNSTAKE are a unified chain\'s with the engine\'s worm', code='no-worm-vm')
            if request[F.HEADER_BYTES + 2] != 1:
                return dict(error='the worm stake is AMBA: side 1', code='malformed')
        if r['kind'] in (WORM_UPLOAD_PART, WORM_REGISTER, WORM_CONTROL) and unified:
            if not worm:
                return dict(error='this unified chain runs no worm (its bundle is not --unified-worm\'s)',
                            code='no-worm-vm')
            if r['kind'] == WORM_CONTROL and request[F.HEADER_BYTES] == 7:
                return dict(error='no FUNDS_OUT on a unified chain: the stake is the row\'s AMBA (UNSTAKE, then '
                                  'WITHDRAW)', code='malformed')
        return None

    def usdc(self, segments, body=None):
        shared = getattr(self.hub,'shared',None)
        if not shared:
            return 404, dict(error='shared USDC disabled',code='disabled')
        if segments[:1] == ['slim']:
            # The same routes with slim term records (usdc_slim.py); terms/CHAIN/GENESIS/ACCOUNT adds that account's root.
            rest, account = segments[1:], None
            if body is None and len(rest) == 4 and rest[0] == 'terms':
                if not rest[3].isdigit():
                    return 400, dict(error='bad account', code='malformed')
                rest, account = rest[:3], int(rest[3])
            if body is None and not (len(rest) == 3 and rest[0] in ('terms', 'proof', 'transfers')):
                return 404, dict(error='unknown shared USDC route', code='unknown')
            if body is not None and rest != ['transfers']:
                return 404, dict(error='unknown shared USDC route', code='unknown')
            with usdc_slim.active(account):
                return self.usdc(rest, body)
        try:
            if body is None and len(segments) == 3:
                route,chain,identity = segments
                key, digest = USDC.hex32(chain), USDC.hex32(identity)
                with shared.db() as db:
                    lookup = {'terms':shared.term_link,'proof':shared.proof,'transfers':shared.status}.get(route)
                    result = lookup(db,key,digest) if lookup else None
                return (200,result) if result else (404,dict(error='unknown record',code='unknown'))
            if not shared.capability():
                return 503, dict(error='shared USDC activation pending',code='unavailable')
            if segments == ['balance'] and body is not None:
                return 200, shared.balance(body)
            if segments == ['quote-order'] and body is not None:
                market = self.hub.chain(body['market'])
                if market is None:
                    raise ValueError('unknown quote market')
                return shared.quote(market, body)
            if segments == ['transfers'] and body is not None:
                source = self.hub.chain(body['sourceMarket'])
                if source is None:
                    raise ValueError('unknown source market')
                return shared.hint(source, bytes.fromhex(body['request']))
            return 404,dict(error='unknown shared USDC route',code='unknown')
        except (KeyError,ValueError,TypeError,struct.error) as error:
            return 400,dict(error=str(error),code='malformed')

    def free_account(self, q):
        """GET /v1/l1/free-account?market=[&root=]: a slot for an OPEN, a hint (the chain decides): the root key's
        own account when it has one (`root`: sha256 of its Falcon public key, hex; `opened` whether its OPEN
        committed on this market), else the keyless slot a funding event bound to that key (an opening deposit or an
        opening transfer's credit: its OPEN goes there) or its KEY parts wait in, else the first keyless slot of this
        chain (from --open-from) that nobody claimed (accounts.json, an OPEN on any market, the bridge), with no key on
        the chain, no other key's funding and no OPEN refused (an opening transfer's hint slot)."""
        c = self.chain_of(q)
        hub = self.hub
        root = str(q.get('root', '')).lower()
        if getattr(hub, 'shared', None):
            if not c.term or not c.term.open or c.term.foreign or c.term.mismatches:
                return 503, dict(error='account authority unavailable', code='incomplete')
            accounts = self.hub.shared.authority_index(c)[0].get(USDC.hex32(root), []) if root else []
            if accounts:
                return 200, dict(market=c.key, account=owner_of(accounts[0]), index=accounts[0], opened=True)
            auth = c.term.market.authority
            if root:
                named = USDC.hex32(root)
                tag = BV.funding_tag(named)
                # A keyless slot a funding event bound to this key (auth.cuh open_funded: an opening deposit, or an
                # opening transfer's credit, the shared-USDC spec, section 10): its OPEN goes there. Else the
                # keyless slot its KEY parts wait in (the earliest pair), unless another key's funding holds it.
                bound = next((a for a, row in sorted(auth.cursors.items()) if row[2] == tag and not auth.keyed(a)), None)
                if bound is None:
                    bound = next((e['slot'] for e in sorted((e for bucket in auth.pending.values() for e in bucket),
                                                            key=lambda e: (e['at'], e['slot']))
                                  if e['hash'] == named and all(e['parts']) and not auth.keyed(e['slot'])
                                  and auth.funded_for(e['slot']) in (0, tag)), None)
                if bound is not None:
                    # `funded`: the slot is bound to this key (its OPEN applies), not only where its KEY parts wait.
                    return 200, dict(market=c.key, account=owner_of(bound), index=bound, opened=False,
                                     funded=auth.funded_for(bound) == tag)
            start = auth.keyless_from if auth.keyless_from is not None else G.ACCOUNTS
            # A free slot (an opening transfer's or opening deposit's hint): keyless, bound to no key's funding, holding
            # no collateral (bridge_chain.cuh open_target), no key's KEY parts waiting in it, no OPEN refused there.
            m = c.term.market
            waiting = {e['slot'] for bucket in auth.pending.values() for e in bucket}
            # (its USDC: a futures row's collateral, a spot market's quote, a unified chain's row's usdc)
            free = next((a for a in range(start,G.ACCOUNTS)
                         if auth.open_target(a, m.held(a, 'USDC')) and a not in waiting and a not in c.open_refused),
                        None)
            if free is None:
                return 404, dict(error='no free account slot',code='unavailable')
            return 200, dict(market=c.key,account=owner_of(free),index=free,opened=False,funded=False)
        bound = hub.accounts.get(f'root:{root}') if root else None
        a = c.term.market.authority if c.term else None
        if bound is None and root and a is not None:
            # A keyless slot an opening deposit funded for this key (auth.cuh open_funded): its OPEN goes there.
            tag = BV.funding_tag(bytes.fromhex(root))
            bound = next((s for s, row in sorted(a.cursors.items()) if row[2] == tag and not a.keyed(s)), None)
        if bound is None and root and a is not None:
            # Else the keyless slot this key's KEY parts wait in (the earliest pair: the one the validators' observers
            # name the key's deposits by, bridge_validators.Recipients.set_pending), so its first deposit funds it.
            named = bytes.fromhex(root)
            bound = next((e['slot'] for e in sorted((e for bucket in a.pending.values() for e in bucket),
                                                    key=lambda e: (e['at'], e['slot']))
                          if e['hash'] == named and all(e['parts']) and not a.keyed(e['slot'])
                          and a.funded_for(e['slot']) in (0, BV.funding_tag(named))), None)
        if bound is not None:
            key = c.opened_key(bound)
            return 200, {"market": c.key, "account": owner_of(bound), "index": bound,
                         "opened": key is not None and hashlib.sha256(key).hexdigest() == root}
        start = a.keyless_from if a is not None and a.keyless_from is not None else G.KEYLESS_FROM
        if start is None:
            return 404, {"error": "this chain has no keyless account slots (--open-from)"}
        claimed = set(hub.accounts.values()) | set(hub.opened) | c.open_refused | set(c.funding)
        if hub.bridge:
            claimed |= {int(x) for x in hub.bridge.state['accounts']}
        if a is not None:      # slots where a key waits to open (its KEY parts sent, its opening deposit to come)
            claimed |= {e['slot'] for bucket in a.pending.values() for e in bucket}
        # Keyless and bound to no key's funding (an OPEN's ACCOUNT_TAKEN, an opening deposit's binding). Not
        # open_target's empty-slot rule: that is an opening transfer's (bridge_chain.cuh, TC_MARKET_TRANSFER builds:
        # the shared path above), and an unbacked chain gives every slot, the keyless ones too, the test allocation.
        free = next((s for s in range(start, G.ACCOUNTS)
                     if s not in claimed and not (a and (a.keyed(s) or a.funded_for(s)))), None)
        if free is None:
            return 404, {"error": "no free account slot"}
        return 200, {"market": c.key, "account": owner_of(free), "index": free, "opened": False}

    def account_nonces(self, q):
        """GET /v1/l1/account-nonces?market=&account=: the account's committed authority as the chain keeps it (the
        replay's Authority, carried across terms): the next root nonce, each session (id, its key field: the Ed25519 key
        or sha256 of the Falcon key, revoked, the next nonce above the highest used), and the root its root requests
        verify with now: `root` sha256 of its Falcon key (after a ROOT_CHANGE the new one; null without a key) and
        `slh` its SLH-DSA half (hex; null for a Falcon-only root), so a client sees a root change by reading it
        (docs/keys-and-identity.md)."""
        c = self.chain_of(q)
        who = str(q.get('account', ''))
        account = int(who[len('l1-account-'):] if who.startswith('l1-account-') else who)
        if not 0 <= account < G.ACCOUNTS:
            return 400, {"error": "no such account slot"}
        if not c.term:
            return 503, {"error": "the chain is between terms; try again in a moment"}
        a = c.term.market.authority
        root = c.root_key(account)
        half = a.slh(account)
        return 200, {"market": c.key, "account": owner_of(account), "opened": c.opened_key(account) is not None,
                     "root": hashlib.sha256(root).hexdigest() if root else None, "slh": half.hex() if half else None,
                     "position": c.term.market.position, "rootNext": a.cursor(account)[0],
                     "sessions": [{"session": v['id'], "public": v['key'], "revoked": not v['active'], "next": v['top']}
                                  for v in sorted(a.sessions, key=lambda v: v['id']) if v['account'] == account]}

    @staticmethod
    def pieces(body):
        """A paired root's 12 SLH_PART requests (`pieces`, hex) that follow its CASH request
        (docs/keys-and-identity.md); None for a Falcon-only root's request (no pieces)."""
        pieces = body.get('pieces')
        if pieces is None:
            return None
        if not isinstance(pieces, list) or len(pieces) != F.SLH_PIECES:
            raise ValueError(f'pieces: the {F.SLH_PIECES} SLH_PART requests (hex) of a paired root\'s request')
        out = [bytes.fromhex(str(p)) for p in pieces]
        if any(parse_request(p)['kind'] != F.SLH_PART for p in out):
            raise ValueError('pieces: SLH_PART requests only')
        return out

    def signed(self, body):
        """The account's own signed CASH request (`request`, hex) a bridge move carries; None with legacy signing
        and none given (the gateway signs with its TEST keys)."""
        if self.hub.legacy_signing and 'request' not in body:
            return None
        if 'request' not in body:
            raise ValueError("request: the account's signed CASH request (hex); this gateway signs for no one")
        request = bytes.fromhex(str(body['request']))
        if parse_request(request)['kind'] != F.CASH:
            raise ValueError('request is not a CASH request')
        return request

    def transfer(self, body):
        """Bridge: cash into a market (direction in) or free collateral back to cash (out); amount in USDC base
        units (10^-6 USDC)."""
        bridge = self.hub.bridge
        if bridge is None:
            return 404, {"error": "the bridge is off (--bridge)"}
        c = self.chain_of(body)
        account = self.resolve_account(body)
        direction = str(body.get('direction', 'in'))
        if direction not in ('in', 'out'):
            return 400, {"error": "direction is in or out"}
        try:
            pend = bridge.transfer(account, c, int(body.get('amount', 0)), direction, request=self.signed(body),
                                   pieces=self.pieces(body))
        except B.Refused as error:
            return 409, {"error": str(error)}
        if pend is None:
            return 503, {"error": "the chain is between terms; try again in a moment"}
        return self.finish(c, pend, account)

    @staticmethod
    def destination(bridge, body, asset):
        """A withdrawal's destination and the wallet whose token account it is, if any: `destination` (a token
        account), else `wallet`'s derived token account. Both checked as Solana addresses (base58, 32 bytes) before
        anything is signed, sent or recorded (ValueError: 400; a name that is no address stopped every later release:
        review of 1 December, finding 1). The wallet's token account is only computed here, never made: the wallet
        opens it and pays its rent (`unopened`; a payer that made it was drained: finding 2 of 1 December, 12-08)."""
        destination, wallet = str(body.get('destination') or ''), body.get('wallet')
        derived = None
        if wallet is not None:
            wallet = str(wallet)
            B.address(wallet)
            if hasattr(bridge.source, 'wallet_account'):
                derived = B.b58encode(bridge.source.wallet_account(asset, wallet))
        if not destination:
            destination = derived or ''
        if not destination:
            raise ValueError('destination (a token account) or wallet')
        B.address(destination)
        return destination, (wallet if derived is not None and destination == derived else None)

    @staticmethod
    def unopened(bridge, asset, destination):
        """A 409 before anything is sent when the destination token account does not exist: the bridge never makes
        one (B.token_account_missing), so the withdrawal would wait with the account debited. None to go on."""
        try:
            missing = B.token_account_missing(bridge.source, asset, destination)
        except Exception:
            return 503, {"error": "could not check the destination's token account on Solana; try again in a moment"}
        if missing:
            return 409, {"error": B.NO_TOKEN_ACCOUNT, "code": "no-token-account", "destination": destination}
        return None

    def withdraw(self, body):
        """Bridge: cash out to Solana (asset USDC or AMBA, amount in base units) to `destination` (a token account)
        or to `wallet`'s own token account (which must exist: the bridge never pays to make one); with `market`, the
        amount first leaves that market's free collateral for cash."""
        bridge = self.hub.bridge
        if bridge is None:
            return 404, {"error": "the bridge is off (--bridge)"}
        account = self.resolve_account(body)
        asset, amount = str(body.get('asset', 'USDC')).upper(), int(body.get('amount', 0))
        if getattr(bridge, 'mode', None) == 'validators':
            return self.withdraw_validators(bridge, body, account, asset, amount)
        if asset not in B.ASSETS:
            return 400, {"error": f"asset is one of {sorted(B.ASSETS)}"}
        destination, wallet = self.destination(bridge, body, asset)
        refused = self.unopened(bridge, asset, destination)
        if refused:
            return refused
        try:
            request = None
            if not self.hub.legacy_signing and not body.get('market'):
                # Cash leaves only through a market withdraw its account signed.
                return 400, {"error": "market and request (the account's signed CASH withdraw to the destination)"}
            if body.get('market'):
                if asset != B.MARKET_ASSET:
                    return 400, {"error": f"a market holds {B.MARKET_ASSET}"}
                c = self.chain_of(body)
                # The destination is fixed before the market withdraw is signed: the request commits to it, and
                # the release is signed only for it (docs/bridge.md).
                signed = self.signed(body)
                pend = bridge.transfer(account, c, amount, 'out', destination, signed, pieces=self.pieces(body))
                if pend is None:
                    return 503, {"error": "the chain is between terms; try again in a moment"}
                status, out = self.finish(c, pend, account)
                if status != 200 or not B.chain_released(pend.reply):
                    # The chain's committed outcome, not the replay's (finding 4).
                    return 409, dict(out, error="the market did not release that much")
                # The CASH request itself (a paired root's last piece's reply is the request's own, its bytes not).
                request = signed if signed is not None else pend.request
            w = bridge.withdraw(account, asset, amount, destination, request, wallet=wallet)
        except B.Refused as error:
            return 409, {"error": str(error)}
        return 200, {"account": owner_of(account), "withdrawal": w}

    def withdraw_validators(self, bridge, body, account, asset, amount):
        """Validators mode: out of `market` to `destination` (or `wallet`'s token account): the market withdraw
        names it, and the validators sign the release from their committed state. Released or not is the chain's
        committed outcome (B.chain_released), never the replay's: a 409 here means the chain did not debit."""
        if getattr(self.hub, 'shared', None) and asset == B.MARKET_ASSET:
            raw = self.signed(body)
            header = parse_request(raw)
            source = self.hub.chain(header['market'])
            if (source is None or header['kind'] != F.CASH or raw[105] != OP_WITHDRAW or raw[32:64] != bridge.chain_id(source)
                    or ('market' in body and self.hub.chain(body['market']) is not source)
                    or header['account'] != account):
                return 400, dict(error='withdrawal scope differs from signed header',code='wrong-market')
            body = dict(body,market=source.key)
        spot = bool(body.get('market')) and getattr(self.chain_of(body), 'spot', False)
        if asset == 'AMBA' and not spot:
            return self.withdraw_amba_validators(bridge, body, account)
        if asset not in (B.MARKET_ASSET, 'AMBA') or not body.get('market'):
            return 400, {"error": f"a withdrawal leaves a market ({B.MARKET_ASSET}, or AMBA from a spot market): name "
                                  "the market"}
        c = self.chain_of(body)
        destination, wallet = self.destination(bridge, body, asset)
        refused = self.unopened(bridge, asset, destination)
        if refused:
            return refused
        try:
            pend, w = bridge.withdraw_market(account, c, amount, destination, self.signed(body), wallet=wallet,
                                             asset=asset)
        except B.Refused as error:
            return 409, {"error": str(error)}
        if pend is None:
            return 503, {"error": "the chain is between terms; try again in a moment"}
        status, out = self.finish(c, pend, account)
        if w is None and bridge.shared and (out.get('outcome') or {}).get('kind') == 'backup':
            return 202, dict(out,status='awaiting-backup')
        if w is None:
            return (409 if status == 200 else status), dict(out, error="the market did not release that much")
        if out.get('outcome') is None:
            # The chain applied the withdraw (its certified row) and the replay refused it: a mismatch, counted and
            # alerted (outcome-mismatch); the withdrawal is recorded and released all the same.
            out = dict(out, chainOutcome=pend.reply.get('chain'))
        return 200, dict(out, withdrawal={k: v for k, v in w.items() if k != 'request'})

    def withdraw_amba_validators(self, bridge, body, account):
        """Validators mode, worm stake (docs/worm.md): the owner's own signed FUNDS_OUT
        (`request`, hex: a kind-21 CONTROL, op 7, worm id 0: amount, after, destination; `pieces`, a paired root's 12
        SLH_PART requests) out of a VM-on `market`'s bank, to the destination it names (`destination` or `wallet`, if
        given, must name the same token account). Once the chain applied it (its committed row), the validators sign
        its release from that row and it is sent to Solana for the AMBA mint (B.ValidatorBridge.withdraw_amba). 409:
        the chain did not apply it (a v2 refusal is named: insufficient-funds, wrong-total, ...)."""
        if not body.get('market') or 'request' not in body:
            return 400, {"error": "market and request (the owner's signed FUNDS_OUT, hex)"}
        c = self.chain_of(body)
        request = bytes.fromhex(str(body['request']))
        try:
            f = BV.parse_funds_out(request)
        except ValueError as error:
            return 400, {"error": str(error)}
        if body.get('amount') and int(body['amount']) != f['amount']:
            return 400, {"error": "the FUNDS_OUT names another amount"}
        if not body.get('destination') and body.get('wallet') is None:
            body = dict(body, destination=B.b58encode(f['destination']))
        destination, wallet = self.destination(bridge, body, 'AMBA')
        refused = self.unopened(bridge, 'AMBA', destination)
        if refused:
            return refused
        try:
            pend, w = bridge.withdraw_amba(account, c, request, destination, wallet=wallet, pieces=self.pieces(body))
        except B.Refused as error:
            return 409, {"error": str(error)}
        if pend is None:
            return 503, {"error": "the chain is between terms; try again in a moment"}
        status, out = self.finish(c, pend, account)
        if w is None:
            return (409 if status == 200 else status), dict(out, error="the chain did not apply that FUNDS_OUT")
        return 200, dict(out, withdrawal={k: v for k, v in w.items() if k not in ('request', 'piece')})

    def release(self, body):
        """Validators mode: pay out a committed withdraw (any account's, signed by its root and relayed): its
        market, position, request (hex) and the destination it commits to. The request must be a withdraw of this
        market chain signed by its account's root key (checked here, before any work: review of 1 December,
        finding 9), and its destination a Solana address."""
        bridge = self.hub.bridge
        if getattr(bridge, 'mode', None) != 'validators':
            return 404, {"error": "releases are the validators' in validators mode only"}
        c = self.chain_of(body)
        request = bytes.fromhex(str(body['request']))
        # The asset is the request's: a spot market's withdraw names it in its side (service_spot.py; the site's
        # passkey withdraw of AMBA asks here by position), any other market's is USDC. `asset`, when given, must agree.
        asset = 'AMBA' if (getattr(c, 'spot', False) and len(request) > F.HEADER_BYTES + 2 and
                           request[F.HEADER_BYTES + 2] == 1) else B.MARKET_ASSET
        if str(body.get('asset') or asset).upper() != asset:
            return 400, {"error": f"the request withdraws {asset}", "code": "wrong-asset"}
        # `wallet`: the owner of `destination` when it is that wallet's token account, made when released (as a
        # withdraw's; self.destination checks both and names the wallet only for its own derived account).
        destination, wallet = self.destination(bridge, body, asset)
        position = int(body['position'])
        if getattr(c, 'unified', False):
            # A unified chain: a reply's `position` is the section's; the release job names the chain's, found by the
            # request's own bytes (the open term's replay, else the term ledgers).
            import service_unified as SU
            found = SU.chain_position_of(c, request)
            if found is None:
                return 409, {"error": "that withdraw request has not committed on this chain"}
            position = found
        try:
            bridge.check_signed(c, request)
            w = bridge.release_request(c, position, request, destination, wallet=wallet)
        except B.Refused as error:
            return 409, {"error": str(error)}
        return 200, {"withdrawal": {k: v for k, v in w.items() if k != 'request'}}

    def deposit_transaction(self, body):
        """Bridge: an unsigned Deposit for the browser's wallet to sign (it is then sent with `submit`)."""
        bridge = self.hub.bridge
        if bridge is None or not hasattr(bridge.source, 'prepare_deposit'):
            return 404, {"error": "no Solana cluster behind the bridge"}
        opening = self.opening_recipient(bridge, body)
        account = opening[0] if opening else self.resolve_account(body)
        asset, amount = str(body.get('asset', 'USDC')).upper(), int(body.get('amount', 0))
        if asset not in B.ASSETS or amount <= 0:
            return 400, {"error": "asset USDC or AMBA, amount > 0 (base units)"}
        if getattr(bridge, 'mode', None) == 'validators' and asset == 'AMBA' and body.get('to') == 'pool':
            # AMBA into the credit pool (carryover.Carryover.poll_deposits): the ledger of the account's pool id, its
            # first root key's recipient (credit_gateway.account_id), on no market chain.
            credit = self.hub.credit
            carry = getattr(credit, 'carryover', None) if credit is not None else None
            if carry is None or not carry.deposits_on():
                return 404, {"error": "deposits to the pool need the credit pool and its Solana reader"}
            _, home, pool_id = credit.resolve(body)
            if home is None or pool_id is None:
                return 400, {"error": "no root key for that account on that market", "code": "unknown-recipient"}
            carry.watch(pool_id)
            who = bytes.fromhex(pool_id)
        elif getattr(bridge, 'mode', None) == 'validators' and asset == 'AMBA':
            # Worm stake from bridged AMBA (docs/worm.md): the account's ledger on the AMBA mint,
            # its recipient the market chain's (v2), on a VM-on market only; no opening form (AMBA funds a keyed owner).
            if not body.get('market'):
                return 400, {"error": "an AMBA deposit names its market (a spot market's base side, or a VM-on "
                                      "market's worm stake)"}
            c = self.chain_of(body)
            if not bridge.amba_on(c):
                return 400, {"error": "AMBA deposits go to a spot market or a VM-on market (worm stake)",
                             "code": "no-worm-vm"}
            if opening and not getattr(c, 'spot', False):
                return 400, {"error": "worm stake funds a keyed owner: an AMBA opening deposit opens a spot market's "
                                      "slot only", "code": "no-opening"}
            try:
                # A spot market's AMBA opening deposit (a keyless slot, `root` its key waiting there): the key's
                # recipient on that chain, as a USDC opening deposit's.
                who = opening[1] if opening else bridge.recipient_of(account, c)
            except B.Refused as error:
                return 400, dict(error=str(error), code='unknown-recipient')
            with self.hub.lock:
                bridge.touch(account)            # its ledger read first by the validators' observers (hint)
                bridge.save()
        elif getattr(bridge, 'mode', None) == 'validators':
            if getattr(self.hub, 'shared', None) and 'market' not in body:
                config = self.hub.shared.capability()
                if not config:
                    return 503, dict(error='home market unavailable',code='unavailable')
                body = dict(body,market=config['homeMarket'])
            # Cash is per market: the deposit names the market chain's recipient for the account.
            if asset != B.MARKET_ASSET or not body.get('market'):
                return 400, {"error": f"a deposit goes into a market ({B.MARKET_ASSET}): name the market"}
            try:
                who = opening[1] if opening else bridge.recipient_of(account, self.chain_of(body))
            except B.Refused as error:
                return 400, dict(error=str(error), code='unknown-recipient')
        else:
            who = bridge.recipient_of(account)
        tx = bridge.source.prepare_deposit(asset, str(body['wallet']), who, amount)
        return 200, {"account": owner_of(account), "asset": asset, "amount": str(amount), "transaction": tx}

    def opening_recipient(self, bridge, body):
        """An opening deposit's Deposit (a keyless slot opens only once a
        deposit funded it for its key): `account` a keyless slot of the market named, `root` sha256 of the Falcon key
        whose two KEY parts are pending for it there (the replay's); (account, the key's recipient on that chain), and
        the slot is watched by the validators' observers (the bridge's accounts, Observer's hint). None when the body
        names no root, or the slot has a key (its own recipient then)."""
        root = str(body.get('root') or '').lower()
        if not root or getattr(bridge, 'mode', None) != 'validators' or not body.get('market'):
            return None
        who = str(body.get('account', ''))
        if not who.startswith('l1-account-'):
            raise ValueError('account is l1-account-<n>')
        account = int(who[len('l1-account-'):])
        c = self.chain_of(body)
        if not 0 <= account < G.ACCOUNTS or c.term is None:
            raise ValueError('no such account slot on this chain now')
        a = c.term.market.authority
        if a.keyed(account):
            return None
        key = a.joined(bytes.fromhex(root), account)
        if key is None:
            raise ValueError('send the key\'s two KEY parts for this slot first (an opening deposit names its key)')
        if a.funded_for(account) not in (0, BV.funding_tag(bytes.fromhex(root))):
            raise ValueError('this slot is funded for another key: ask /v1/l1/free-account again')
        with self.hub.lock:
            bridge.touch(account)
            bridge.save()
        return account, BV.recipient(c.term.chain, key)

    def submit(self, body):
        bridge = self.hub.bridge
        if bridge is None or not hasattr(bridge.source, 'submit'):
            return 404, {"error": "no Solana cluster behind the bridge"}
        try:
            return 200, {"signature": bridge.source.submit(str(body['transaction']))}
        except B.Refused as error:
            return 409, {"error": str(error)}

    def faucet(self, body, client):
        """TEST tokens on devnet for a site wallet: 1,000 USDC (dev), 100 AMBA (dev), devnet SOL if it has little
        (bridge_solana.DevnetSolana.faucet: devnet only, signed and paid by the dev mints' own authority, nothing for a
        wallet that has it all). Once a wallet a day and FAUCET_PER_CLIENT a client address an hour (`client`:
        Handler.client, the visitor's address as the site's proxy forwards it). Kept in <state>/faucet.json."""
        bridge = self.hub.bridge
        if bridge is None or not hasattr(bridge.source, 'faucet'):
            return 404, {"error": "no test faucet behind the bridge"}
        if getattr(bridge.source, 'cluster', None) != 'devnet':
            return 404, {"error": "the test faucet runs on devnet only"}
        wallet = str(body.get('wallet', ''))
        B.address(wallet)
        path = self.hub.root / 'faucet.json'
        with self.faucet_lock:
            try:
                book = json.loads(path.read_text())
            except (OSError, ValueError):
                book = {}
            now = time.time()
            wallets = {w: t for w, t in book.get('wallets', {}).items() if now - t < self.FAUCET_WALLET_S}
            clients = {a: [t for t in ts if now - t < self.FAUCET_CLIENT_S] for a, ts in book.get('clients', {}).items()}
            clients = {a: ts for a, ts in clients.items() if ts}
            if wallet in wallets:
                return 429, {"error": "this wallet had its test tokens in the last day"}
            if len(clients.get(client, [])) >= self.FAUCET_PER_CLIENT:
                return 429, {"error": "too many test token requests from this address; try again in an hour"}
            # Held while it is sent (a second request for the wallet meanwhile is a 429), and given back if nothing
            # went: a refused or failed send spends neither the wallet's day nor the client's hour.
            wallets[wallet] = now
            clients.setdefault(client, []).append(now)
            self.hub.save('faucet', dict(wallets=wallets, clients=clients))
        report = {}
        try:
            signature = bridge.source.faucet(wallet, {'USDC': 1000 * 10 ** 6, 'AMBA': 100 * 10 ** 9}, report=report)
        except Exception as error:
            self.faucet_undo(path, wallet, client, now)
            if isinstance(error, B.Refused):
                return 409, {"error": str(error)}
            raise
        return 200, {"signature": signature, "notMintable": report.get('notMintable', [])}

    def faucet_undo(self, path, wallet, client, at):
        """Give back the wallet's day and the client's hour that a faucet request held from `at`: its send was refused
        or failed, so nothing was paid."""
        with self.faucet_lock:
            try:
                book = json.loads(path.read_text())
            except (OSError, ValueError):
                return
            wallets, clients = book.get('wallets', {}), book.get('clients', {})
            if wallets.get(wallet) == at:
                del wallets[wallet]
            if at in clients.get(client, []):
                clients[client].remove(at)
                if not clients[client]:
                    del clients[client]
            self.hub.save('faucet', dict(wallets=wallets, clients=clients))

    @staticmethod
    def finish(c, pend, account):
        if not pend.done.is_set() or pend.reply is None:
            return 202, {"status": "unanswered", "account": owner_of(account), "market": c.key,
                         "message": "the chain has not replied; it may have dropped the request (no busy reply yet)"}
        reply = pend.reply
        out = {"account": owner_of(account), "market": c.key, "admission": reply['admission'], "range": reply['range'],
               "position": reply['position']}
        cert = reply.get('certificate')
        if cert:
            out['certificate'] = {k: cert[k] for k in ('range', 'position', 'signers', 'stateRoot', 'receiptRoot')}
        if reply.get('proof'):
            out['proof'] = reply['proof']     # the row checked against the certificate's receipt root
        if reply['admission'] != APPLIED:
            control = (reply.get('chain') or {}).get('control') or 0
            if reply['admission'] == WORM_REFUSED or (reply['admission'] == MALFORMED and control):
                # A v2 refusal names its class and code (no position, no nonce used: the request may be sent again once
                # fixed): class 2 a v2 rule (WORM_VM_REFUSALS), class 1 a malformed v2 body.
                out['refusal'] = {"control": control, "class": control >> 8, "code": control & 0xff,
                                  "name": WORM_VM_REFUSALS.get(control & 0xff) if control >> 8 == 2 else None}
            return 409, dict(out, status="refused")
        outcome = reply.get('outcome')
        if outcome is None and pend.request[:32] == BV.XFER_REQUEST:
            outcome = dict(reply['chain'],kind='transfer-in')
        elif outcome is None and pend.request[64:68] == struct.pack('<I',F.CASH) and pend.request[105] == 12:
            outcome = dict(reply['chain'],kind='transfer-out')
        if outcome is not None and 'section_position' in outcome:
            # A unified chain (the coordinator's ruling of 10 December): the API's `position` is the event's section
            # position (an order's id, what CANCEL names; the card's reply carries it in control | pad << 32, contract
            # 14.1), `chainPosition` the chain's.
            out['chainPosition'] = reply['position']
            out['position'] = outcome['section_position']
        if pend.request[64:68] == struct.pack('<I', F.TRADE):
            out['slot'] = out['position']          # the order's id, as a market's order list names it
        return 200, dict(out, status="committed", outcome=outcome)

    # -- the credit pool (credit_gateway.py) --
    def stake_view(self, q):
        """GET /v1/stake[?account=l1-account-N[&market=]]: the pool, its services, the log; with an account, its AMBA
        (the slot on `market`, default the first market: credit_gateway.CreditPool.resolve)."""
        account = None
        if q.get('account'):
            who = str(q['account'])
            if not who.startswith('l1-account-'):
                raise ValueError('account is l1-account-<n>')
            account = int(who[len('l1-account-'):])
        home = self.hub.credit.home(q.get('market'))
        if home is None:
            raise ValueError("market: one of this gateway's markets (its symbol or key)")
        return self.hub.credit.view(account, home)

    def account_stake(self, owner, market=None):
        """GET /v1/accounts/<owner>/stake[?market=]: the account's AMBA in the pool (free, its stake position); the
        owner a slot on `market` (default the first market: credit_gateway.CreditPool.resolve)."""
        credit = self.hub.credit
        account = int(owner[len('l1-account-'):]) if owner.startswith('l1-account-') and \
            owner[len('l1-account-'):].isdigit() else None
        if credit is None or account is None:
            return {"owner": owner, "amba": "0", "pool": None, "position": None}
        home = credit.home(market)
        who = credit.account_id(home, account) if home is not None else None
        mine = credit.account(who) if who else None
        return {"owner": owner, "id": who, "amba": mine['amba'] if mine else "0",
                "pool": (credit.view() or {}).get('pool'), "position": mine['position'] if mine else None,
                "exits": mine['exits'] if mine else [],
                **{k: mine[k] if mine else "0" for k in ('carried', 'bridged', 'deposited', 'out')}}

    def carryover_view(self, q):
        """GET /v1/carryover[?owner=<solana>]: with an owner, its entry, whether it is claimed and to which L1
        recipient (the site's claim button); without, the summary and the bridge payouts."""
        carry = self.hub.credit.carryover if self.hub.credit is not None else None
        if carry is None or carry.source is None:
            return 404, {"error": "no carryover behind this gateway (--credit and a bridge whose program has entries)"}
        if q.get('owner'):
            return 200, carry.entry_view(str(q['owner']))
        return 200, carry.view()

    def stake(self, body):
        """POST /v1/stake: with legacy signing (TEST) the gateway acts for the account; otherwise the account's root
        signs credit_gateway.stake_message (its id, the action, the amount, its count of signed events)."""
        return self.hub.credit.event(body, None if self.hub.legacy_signing else self.stake_signature)

    def stake_signature(self, account, message, signature, home=None):
        """A stake route's root signature (security finding 20): the key that signs for a stake id is the key that
        defines it. The id is the key the slot's first OPEN bound (credit_gateway.account_key), so the signature
        verifies with the slot's root now (a ROOT_CHANGE's, if any) on a market where that key is the slot's first key
        (Chain.first_key_is: its immutable bridge recipient's), never with another market's key for the same slot
        number. `home`: the market chain the route named the slot on (credit_gateway.CreditPool.resolve). With shared
        USDC the id is that slot's own first key there, so only that market's root signs (a slot number is another
        owner's on another market). Without, the id is the first key bound on any market, and every market where it is
        the slot's first key (one owner opened the slot on each) may sign: any of their roots."""
        credit = self.hub.credit
        home = home if home is not None else credit.home()
        stake_key = credit.account_key(home, account)
        if stake_key is None:
            return 'the account has no root key on the chain (KEY, OPEN)'
        roots = []
        for c in ([home] if getattr(self.hub, 'shared', None) else self.hub.chains):
            public = c.root_key(account) if c.first_key_is(account, stake_key) else None
            if public is not None and all(public != r for _, r in roots):
                roots.append((c, public))
        if not roots:
            return 'no market holds this slot under the key behind its stake id now (try again in a moment)'
        for c, public in roots:
            with c.falcon_lock:
                if signature and c.shared_falcon().verify(public, message, signature):
                    return None
        return 'the root signature does not verify (credit_gateway.stake_message)'

    def resolve_account(self, body):
        if 'account' in body:
            who = str(body['account'])
            if getattr(self.hub, 'shared', None):
                index = int(who.removeprefix('l1-account-'))
                if not 0 <= index < G.ACCOUNTS:
                    raise ValueError('unknown account slot')
                return index
            if not who.startswith('l1-account-'):
                raise ValueError('account is l1-account-<n>')
            account = int(who[len('l1-account-'):])
            if account not in self.hub.accounts.values():
                raise ValueError('unknown account')
            return account
        if not self.hub.legacy_signing:
            raise ValueError('account is l1-account-<n> (an account opens on the chain: /v1/l1/free-account, KEY, OPEN)')
        return self.hub.account_for(str(body['owner']))
