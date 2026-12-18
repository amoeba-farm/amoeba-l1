"""The traffic harness's gate: a sequential FIFO/collateral replay, independent of the kernel.

What decides the expected results:
- `Book`, below: one event at a time, in stream order, price-time priority (FIFO per level),
  the collateral rulebook (docs/markets.md: free = collateral -
  k * (T * max(0, -net) + reserve), checked for the taker after the whole order, refusal
  COLLATERAL_SHORT 15 leaves nothing changed), remainder dropped when the book holds ORDERS
  resting orders (reason 11), self fills consume the resting order with no transfer.
  Written here from that rulebook and checked against the bundle's own spec-written matcher
  (collateral_vectors.Market) event for event (`python3 oracle.py check`). It keeps running
  per-account sums instead of rescanning the book, which makes it about 50x faster; it shares
  no code, table or file with the CUDA sources.
- receipts and roots: the bundle's spec models (format_b_model leaves, commitment_v2_model
  RFC 6962 tree) and the rolling chain as tests/testnet/cb/rolling_stress_replay.py builds it.

The bundle's "fast" oracle path (cb_term_api_gpu.FullyFundedMarket, used by the release replay
when a static bound proves no refusal) is Python too and shares nothing with the kernel, but it
skips the collateral check; this gate never uses it.

The staked-AMBA credit line (docs/markets.md, a TC_CREDIT market) is in Book too:
the credit owner's row holds its cash plus the line L, the credit import ('credit', L*) sets L' = max(L*, L - free),
the owner's limit orders are refused CREDIT_OWNER 16 while L > 0 and its withdraw is bounded by its free cash without
L, a settlement gives L back and records a shortfall D and R, and a withdraw after a short settlement debits
ceil(a * R / (R - D)) (outcome: the recovery x in fills/filled). `python3 oracle.py check` runs its hand-computed
vectors (check_credit). With no credit owner (the default) nothing changes.

Requests the gate cannot judge are refused at generation time (gen.py never emits them):
revocations, deposits/withdrawals after genesis, nonce replays and bad signatures. Every request
in a traffic corpus is admitted (auth APPLIED); the market decides the rest.

The AMBA/USDC spot market (a TC_SPOT build, docs/markets.md) is `SpotBook`: two assets a
row, the grid's cost a lot, both frees; its hand-computed cases are check_spot (`check` runs them), and
traffic/spot_fuzz.py replays random streams through it and the kernel's scalar path (host build) side by side.

The unified engine (TC_UNIFIED, the unified contract) is `UnifiedBook`: one row an account
(USDC, AMBA, the bridge's counters) and every market a section (futures with its own k, terms, record, credit line and
oracle cash; spot with its grid and roll), margin summed across sections, LIST/RETIRE/ROLL, the harness's PLACE. Its
hand vectors are tensor/model/vectors/unified-u1.txt (check_unified; tensor/model/tests/unified.rs reads the same
file), check_unified_equivalence replays Book's and SpotBook's checks through it with one section, and
traffic/unified_fuzz.py drives random streams through it and the engine's host build.
"""
from bisect import bisect_left, insort
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pinned/bundle/driver'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'driver'))   # a kit (score.py plan) keeps the bundle's models in driver/
from commitment_v2_model import ACCOUNTS, ORDERS, TICKS, domain, market_accounts, market_orders, sha, tree_hash  # noqa: E402
from format_b_model import control_leaf, event_leaf, fill_bytes, outcome_head, receipt_leaf  # noqa: E402
import unified_commitment_model as UC  # noqa: E402

T = 1023
COLLATERAL_SHORT, MARKET_CLOSED, CAPACITY, NOT_FOUND, NOT_OWNER = 15, 14, 11, 9, 10
ARITHMETIC_OVERFLOW = 12
# The credit line (docs/markets.md): the owner's limit orders while L > 0 (2.3), an import
# with no credit owner (2.2), no owner (0xFFFFFFFF).
CREDIT_OWNER, BAD_ACCOUNT, NO_CREDIT_OWNER = 16, 5, 0xFFFFFFFF
# Oracle cash (docs/oracle.md): a payout that is not exactly the next, or more than ever came in.
ORACLE_OUT_ORDER = 18
TOTAL_MAX = 1 << 62
REQUEST_DOMAIN = domain('amoeba/tensor/request/v1')
ROLLING_LEAF_DOMAIN = domain('amoeba/tensor/rolling-leaf/v1')
MERKLE_NODE_DOMAIN = domain('amoeba/tensor/merkle-node/v2')
HEADER_BYTES = 104
GRANT, TRADE, CASH = 1, 3, 9
KEY, GRANT_KEYED = 11, 15       # a Falcon session's key parts and its grant (docs/keys-and-identity.md)
SLH_PART, AWAITING_BACKUP = 16, 4   # a paired root's backup signature pieces (docs/keys-and-identity.md)
BODY = struct.Struct('<4B5I3Q')     # version op side flags | market account price qty pad | nonce target reserved0


def reserve(n, b, sb, a, sa):
    bid_gain = T * min(b, max(0, -n)) - sb
    ask_gain = sa - T * max(0, a - max(0, n))
    return max(0, -bid_gain, -ask_gain)


class Book:
    """Price-time order book and collateral rows. Same events, outcomes and state as
    collateral_vectors.Market (checked by `check`)."""

    def __init__(self, k, vpt, lo, accounts=ACCOUNTS, capacity=ORDERS):
        self.k, self.vpt, self.lo, self.capacity = k, vpt, lo, capacity
        self.rows = [[0, 0, 0, 0] for _ in range(accounts)]   # net, collateral, sent, received
        self.agg = [[0, 0, 0, 0] for _ in range(accounts)]    # resting bid lots, bid lots*price, ask lots, ask lots*price
        self.levels = {}                                      # (side, price) -> [[position, account, remaining], ...]
        self.prices = ([], [])                                # sorted prices with orders, per side
        self.orders = 0
        self.fills = []
        self.phase, self.s, self.total, self.pos = 0, 0, 0, 0
        # The credit line (section 2.1): the account that may borrow, L (inside its row), and after a settlement that
        # came up short the shortfall D and everyone else's payouts R.
        self.credit_owner, self.credit_limit, self.short_d, self.short_r = NO_CREDIT_OWNER, 0, 0, 0
        # Oracle cash (docs/oracle.md): every unit ever moved into the oracle
        # ('oracle_in', the account's own cash request) and every unit it ever paid back ('oracle_out', an import).
        self.oracle_in, self.oracle_out = 0, 0
        self.par = {}

    def live(self):
        return self.orders

    def free(self, acct, row=None, agg=None):
        net, coll = (row or self.rows[acct])[:2]
        return coll - self.k * (T * max(0, -net) + reserve(net, *(agg or self.agg[acct])))

    def best(self, side):
        p = self.prices[side]
        return (p[-1] if side == 0 else p[0]) if p else None

    def apply(self, ev):
        self.pos += 1
        self.fills = []
        out = [0, 0, 0, 0, 0, 0]  # status reason fills filled rested notional
        reason = self.run(ev, out)
        return [1, reason, 0, 0, 0, 0] if reason else out

    def run(self, ev, out):
        op, args = ev[0], [int(x) for x in ev[1:]]
        n = len(self.rows)
        if op in ('limit', 'cancel'):
            acct, side, price = args[:3]
            if acct >= n:
                return 5
            if side > 1:
                return 6
            if price >= TICKS:
                return 7
            if op == 'limit' and args[3] == 0:
                return 8
            if self.phase:
                return MARKET_CLOSED
            if op == 'limit' and acct == self.credit_owner and self.credit_limit:
                return CREDIT_OWNER                 # section 2.3: it quotes through WORM_PLACE only; cancels pass
            return self.limit(acct, side, price, args[3], out) if op == 'limit' else self.cancel(acct, side, price, args[3], out)
        if op in ('close', 'settle'):
            if (op == 'close' and self.phase) or self.phase == 2:
                return MARKET_CLOSED
            out[4] = self.orders
            out[5] = sum(o[2] for q in self.levels.values() for o in q)
            self.levels, self.prices, self.orders = {}, ([], []), 0
            self.agg = [[0, 0, 0, 0] for _ in self.rows]
            if op == 'close':
                self.phase = 1
                return 0
            value = args[0]
            s = 0 if value <= self.lo else min((value - self.lo) * self.k // self.vpt, T * self.k)
            for r in self.rows:
                r[1] += r[0] * s
                r[0] = 0
            self.phase, self.s = 2, s
            d = self.settle_credit()
            if d:
                out[2], out[3] = d & 0xFFFFFFFF, d >> 32       # section 2.5: D in fills (low) and filled (high)
            return 0
        if op == 'credit':
            # The credit import (section 2.2, OP_CREDIT 7): the target line L*; never below what the owner's position
            # and quotes could cost.
            owner = self.credit_owner
            if self.phase == 2:
                return MARKET_CLOSED
            if owner == NO_CREDIT_OWNER or owner >= n:
                return BAD_ACCOUNT
            lent = max(args[0], self.credit_limit - self.free(owner))
            if lent > TOTAL_MAX or self.total + lent - self.credit_limit > TOTAL_MAX:
                return COLLATERAL_SHORT             # the rows' bound a deposit has (collateral spec section 4.1)
            self.rows[owner][1] += lent - self.credit_limit
            self.total += lent - self.credit_limit
            self.credit_limit = lent
            out[5] = lent
            return 0
        if op == 'transfer_in':
            acct, amount = args
            if self.total + amount > TOTAL_MAX or self.rows[acct][1] + amount >= 1 << 63:
                return COLLATERAL_SHORT
            self.rows[acct][1] += amount
            self.total += amount
            if self.short_d:
                self.par[acct] = self.par.get(acct, 0) + amount
            out[5] = amount
            return 0
        if op in ('deposit', 'home_deposit'):
            acct, outbound = args
            if acct >= n:
                return 5
            if self.phase and op != 'home_deposit':
                return MARKET_CLOSED
            credit = max(0, outbound - self.rows[acct][3])
            if self.total + credit > TOTAL_MAX or self.rows[acct][1] + credit >= 1 << 63:
                return COLLATERAL_SHORT
            if op == 'home_deposit' and self.short_d and credit:
                self.par[acct] = self.par.get(acct, 0) + credit
            self.rows[acct][3] = max(self.rows[acct][3], outbound)
            self.rows[acct][1] += credit
            self.total += credit
            out[5] = credit
            return 0
        if op == 'oracle_in':
            # Into the oracle (OP_ORACLE_IN 11, tc.cuh do_cash): Open only (admission refuses it in a closed market, as
            # a deposit); free cash only; the credit owner moves none; sent and received are the bridge's.
            acct, amount = args
            if acct >= n:
                return 5
            if self.phase:
                return MARKET_CLOSED
            if amount == 0:
                return 8
            if acct == self.credit_owner:
                return CREDIT_OWNER
            if amount > self.free(acct) or self.oracle_in + amount >= 1 << 64:
                return COLLATERAL_SHORT
            self.rows[acct][1] -= amount
            self.total -= amount
            self.oracle_in += amount
            out[5] = amount
            return 0
        if op == 'oracle_out':
            # The oracle's payout (import OP_ORACLE_OUT 8, settle/chain.cuh oracle_out_reason): exactly the next payout
            # (n - amount == oracle_out), never more out than ever came in (n <= oracle_in); every phase.
            acct, target, amount = args
            if acct >= n:
                return 5
            if amount == 0:
                return 8
            if target < amount or target - amount != self.oracle_out or target > self.oracle_in:
                return ORACLE_OUT_ORDER
            if self.total + amount > TOTAL_MAX:
                return COLLATERAL_SHORT
            self.rows[acct][1] += amount
            self.total += amount
            self.oracle_out = target
            out[5] = amount
            return 0
        if op == 'house_revenue':
            # The house's revenue into the oracle (import OP_HOUSE_REVENUE 9, settle/chain.cuh house_revenue_reason;
            # docs/oracle.md): the credit owner only, an amount > 0 that is exactly its
            # revenue once the market is Final, n = oracle_in after it (else ORACLE_OUT_ORDER). No ring row.
            acct, target, amount = args
            if self.credit_owner == NO_CREDIT_OWNER or acct != self.credit_owner:
                return BAD_ACCOUNT
            if amount == 0:
                return 8
            if self.phase != 2 or amount != self.house_revenue() or target != self.oracle_in + amount or \
                    self.oracle_in + amount >= 1 << 64:
                return ORACLE_OUT_ORDER
            self.rows[acct][1] -= amount
            self.total -= amount
            self.oracle_in = target
            out[5] = amount
            return 0
        if op in ('withdraw', 'transfer_out'):
            acct, amount = args
            if acct >= n:
                return 5
            if amount == 0:
                return 8
            if op == 'transfer_out' and acct == self.credit_owner:
                return CREDIT_OWNER
            if op == 'withdraw' and amount + self.rows[acct][2] >= 1 << 64:
                return 12
            if self.phase == 2 and self.short_d:
                return self.withdraw_short(acct, amount, out, op == 'withdraw')
            # The credit owner's free cash leaves its line out (section 2.3).
            if amount > self.free(acct) - (self.credit_limit if acct == self.credit_owner else 0):
                return COLLATERAL_SHORT
            self.rows[acct][1] -= amount
            if op == 'withdraw':
                self.rows[acct][2] += amount
            self.total -= amount
            out[5] = amount
            return 0
        raise ValueError(op)

    def house_revenue(self):
        """The house's revenue (settle/chain.cuh house_revenue): the credit owner's own cash (its row less the line) above
        its net funding through the bridge (received - sent, counted from 0), never below 0; 0 with no owner or after a
        short settlement."""
        owner = self.credit_owner
        if owner == NO_CREDIT_OWNER or owner >= len(self.rows) or self.short_d:
            return 0
        _, coll, sent, received = self.rows[owner]
        return max(0, coll - self.credit_limit - max(0, received - sent))

    def settle_credit(self):
        """Section 2.5, after the payout pass: the owner's row gives back L; if that leaves it below zero, its row is 0,
        the shortfall D and R (everyone else's payouts) are recorded. Returns D."""
        owner = self.credit_owner
        if owner == NO_CREDIT_OWNER:
            return 0
        row = self.rows[owner]
        paid = row[1]
        real = paid - self.credit_limit
        d = r = 0
        if real >= 0:
            row[1] = real
        else:
            row[1], d, r = 0, -real, self.total - paid
        self.total -= paid - row[1]
        self.credit_limit, self.short_d, self.short_r = 0, d, r
        return d

    def withdraw_short(self, acct, amount, out, withdraw=True):
        """Section 2.6: in a Final market that settled short, `amount` is paid in USDC and the row is debited
        ceil(amount * R / (R - D)); the difference x is the recovery the pool pays in AMBA (fills low, filled high)."""
        d, r = self.short_d, self.short_r
        par = self.par.get(acct, 0)
        paid = min(par, amount)
        legacy = amount - paid
        if legacy and r <= d:
            return COLLATERAL_SHORT
        debit = -(-legacy * r // (r - d)) if legacy else 0
        if debit > self.free(acct) - par:
            return COLLATERAL_SHORT
        x = debit - legacy
        debit += paid
        if paid:
            if paid == par:
                del self.par[acct]
            else:
                self.par[acct] -= paid
        self.rows[acct][1] -= debit
        if withdraw:
            self.rows[acct][2] += amount
        self.total -= debit
        out[2], out[3], out[5] = x & 0xFFFFFFFF, x >> 32, amount
        return 0

    def plan(self, acct, side, price, qty):
        """The fills a limit would make, without changing anything: [(order, price, take)], remainder."""
        opp, rem, fills = side ^ 1, qty, []
        prices = self.prices[opp]
        walk = iter(prices) if opp == 1 else reversed(prices)
        for p in walk:
            if (side == 0 and p > price) or (side == 1 and p < price):
                break
            for order in self.levels[(opp, p)]:
                take = min(rem, order[2])
                fills.append((order, p, take))
                rem -= take
                if not rem:
                    return fills, 0
        return fills, rem

    def project_limit(self, acct, side, price, qty):
        fills, rem = self.plan(acct, side, price, qty)
        row, agg = list(self.rows[acct]), list(self.agg[acct])
        consumed = 0
        for order, p, take in fills:
            consumed += take == order[2]
            if order[1] == acct:                    # self fill: own resting order on the other side shrinks
                agg[2 * (side ^ 1)] -= take
                agg[2 * (side ^ 1) + 1] -= take * p
            else:
                lots = take if side == 0 else -take
                row[0] += lots
                row[1] -= lots * p * self.k
        rests = rem and self.orders - consumed < self.capacity
        if rests:
            agg[2 * side] += rem
            agg[2 * side + 1] += rem * price
        return fills, rem, rests, row, self.free(acct, row, agg)

    def limit(self, acct, side, price, qty, out):
        fills, rem, rests, row, projected = self.project_limit(acct, side, price, qty)
        if any(not -(1 << 63) <= n < 1 << 63 for n in row[:2]):
            return ARITHMETIC_OVERFLOW
        if projected < 0:
            return COLLATERAL_SHORT
        opp = side ^ 1
        for order, p, take in fills:
            maker = order[1]
            order[2] -= take
            if maker != acct:
                lots = take if side == 0 else -take
                self.rows[maker][0] -= lots
                self.rows[maker][1] += lots * p * self.k
            self.agg[maker][2 * opp] -= take
            self.agg[maker][2 * opp + 1] -= take * p
            self.fills.append((order[0], maker, p, take))
            if not order[2]:
                level = self.levels[(opp, p)]
                level.pop(0)                        # fills take orders front to back
                self.orders -= 1
                if not level:
                    del self.levels[(opp, p)]
                    del self.prices[opp][bisect_left(self.prices[opp], p)]
            out[2] += 1
            out[3] += take
            out[5] += take * p
        self.rows[acct][0], self.rows[acct][1] = row[0], row[1]
        if rem:
            if not rests:
                out[1] = CAPACITY
            else:
                level = self.levels.get((side, price))
                if level is None:
                    level = self.levels[(side, price)] = []
                    insort(self.prices[side], price)
                level.append([self.pos, acct, rem])
                self.orders += 1
                self.agg[acct][2 * side] += rem
                self.agg[acct][2 * side + 1] += rem * price
                out[4] = rem
        return 0

    def cancel(self, acct, side, price, target, out):
        level = self.levels.get((side, price))
        if not level:
            return NOT_FOUND
        for i, order in enumerate(level):
            if order[0] == target:
                break
        else:
            return NOT_FOUND
        if order[1] != acct:
            return NOT_OWNER
        level.pop(i)
        self.orders -= 1
        if not level:
            del self.levels[(side, price)]
            del self.prices[side][bisect_left(self.prices[side], price)]
        self.agg[acct][2 * side] -= order[2]
        self.agg[acct][2 * side + 1] -= order[2] * price
        out[4] = order[2]
        return 0

    def resting(self, side, price, position):
        """The order at (side, price) placed at `position`, or None."""
        for order in self.levels.get((side, price), ()):
            if order[0] == position:
                return order
        return None

    def state_words(self):
        words = [self.pos, self.total, self.orders, 1]
        words.extend(v & ((1 << 64) - 1) for row in self.rows for v in row)
        for side in (0, 1):
            for price in self.prices[side]:
                for position, account, remaining in self.levels[(side, price)]:
                    words.extend((side * 1024 + price, position, account, remaining))
        return words


def append_rolling(frontier, leaf):
    level = 0
    while level < len(frontier) and frontier[level] is not None:
        leaf = sha(MERKLE_NODE_DOMAIN + frontier[level] + leaf)
        frontier[level] = None
        level += 1
    if level == len(frontier):
        frontier.append(leaf)
    else:
        frontier[level] = leaf


def rolling_root(frontier):
    tip = None
    for subtree in frontier:
        if subtree is not None:
            tip = subtree if tip is None else sha(MERKLE_NODE_DOMAIN + subtree + tip)
    return tip.hex()


class Replay:
    """The expected execution of an ordered stream: receipts, roots per range, state."""

    def __init__(self, terms, collateral):
        lo, vpt, k = terms
        self.book = Book(k, vpt, lo, accounts=market_accounts(len(collateral)), capacity=market_orders(len(collateral)))
        for account, amount in enumerate(collateral):
            self.book.rows[account][1] = amount
        self.book.total = sum(collateral)
        self.frontier = []
        self.position = 0           # stream index (0-based) of the next request
        self.fills = 0
        self.last = None
        self.contexts = {}          # account -> a paired root's request (signed bytes) its pieces are carrying

    def apply(self, request):
        """One signed request in stream order; returns its receipt leaf."""
        kind = struct.unpack_from('<I', request, 64)[0]
        signed_len = HEADER_BYTES + struct.unpack_from('<I', request, 96)[0]
        request_hash = sha(REQUEST_DOMAIN + request[:signed_len])
        book = self.book
        account = struct.unpack_from('<I', request, 72)[0]
        committed = any(request[76:80]) or any(request[100:104])
        if kind == SLH_PART and struct.unpack_from('<Q', request, 88)[0] == 11:
            # A paired root's last piece: its request applies here (CONTROL_OK), the leaf naming that request.
            signed = self.contexts.pop(account)
            book.pos += 1
            book.fills = []
            self.last = None
            self.last_head = (struct.unpack_from('<I', signed, 64)[0], 0)
            leaf = control_leaf(sha(REQUEST_DOMAIN + signed), book.pos, self.last_head[0], 0)
        elif kind == SLH_PART or (kind in (GRANT, GRANT_KEYED) and committed):
            # A paired root's grant opens its backup context, and each piece but the last takes a position: AWAITING_BACKUP.
            if kind != SLH_PART:
                self.contexts[account] = request[:signed_len]
            book.pos += 1
            book.fills = []
            self.last = None
            self.last_head = (kind, AWAITING_BACKUP)
            leaf = control_leaf(request_hash, book.pos, kind, AWAITING_BACKUP)
        elif kind in (GRANT, KEY, GRANT_KEYED):
            # A grant applied with CONTROL_OK (the corpus never fills the session table), or a KEY part (auth.cuh
            # apply_key: a position, control 0): a control leaf of its own kind.
            book.pos += 1
            book.fills = []
            self.last = None
            self.last_head = (kind, 0)
            leaf = control_leaf(request_hash, book.pos, kind, 0)
        elif kind == TRADE:
            _, op, side, _, _, account, price, qty, _, _, target, _ = BODY.unpack_from(request, HEADER_BYTES)
            if op == 1:
                outcome = book.apply(('limit', account, side, price, qty))
            elif op == 2:
                outcome = book.apply(('cancel', account, side, price, target))
            else:
                raise ValueError(f'trade op {op} is not judged by this gate')
            self.last = outcome
            self.fills += len(book.fills)
            leaf = event_leaf(request_hash, [fill_bytes(*f) for f in book.fills], outcome_head(book.pos, *outcome))
        else:
            raise ValueError(f'request kind {kind} is not judged by this gate')
        receipt = receipt_leaf(leaf, 0, 0)
        append_rolling(self.frontier, sha(ROLLING_LEAF_DOMAIN + struct.pack('<QI', self.position, 0) + sha(request) + receipt))
        self.position += 1
        return receipt

    def range(self, requests):
        receipts = [self.apply(r) for r in requests]
        return dict(receipt_root=tree_hash(receipts).hex(), rolling_root=rolling_root(self.frontier))

    def state_words(self):
        return self.book.state_words()


# ---- The AMBA/USDC spot market (TC_SPOT; docs/markets.md) ------------------------------
OP_LIMIT, OP_CANCEL, OP_DEPOSIT, OP_WITHDRAW, OP_BRIDGE_IN = 1, 2, 8, 9, 10
BAD_VERSION, BAD_FORMAT, BAD_MARKET, UNKNOWN_OP, BAD_SIDE, BAD_PRICE, BAD_QTY = 1, 2, 3, 4, 6, 7, 8
ASSET_QUOTE, ASSET_BASE = 0, 1          # a cash op's asset, in its side
SPOT_ACCOUNTS_LEAF = domain('amoeba/tensor/accounts-leaf/s1')
SPOT_MARKET_S1 = domain('amoeba/tensor/market-state/s1')
SPOT_MARKET_S2 = domain('amoeba/tensor/market-state/s2')


class SpotBook:
    """The spot market (a TC_SPOT build): one book swapping the base (AMBA) for the quote (USDC) on a grid of TICKS
    prices, tick p costing cost(p) = lo + p * step quote units a lot of `lot` base units. Written from the design's
    section 2; it shares no code, table or file with the CUDA sources (tc.cuh keeps running sums per account, this
    keeps each account's resting orders and adds them up):
    - a row is base, quote, base received, base sent, quote received, quote sent;
    - each resting bid holds back its lots times its own tick's cost in quote, each resting ask its lots times `lot`
      in base; an asset's free is what the row holds less what its resting orders hold back;
    - a buy of q at p is admitted when q * cost(p) <= free quote, a sell when q * lot <= free base, else refused whole
      (COLLATERAL_SHORT 15). It then crosses the other side, best price first and FIFO within a price, each fill at
      the resting order's price: `lot` base a lot from seller to buyer, that price's cost a lot back. A fill against
      the account's own order consumes it and moves nothing. The rest rests while the book has room, else it is
      dropped (accepted, REMAINDER_DROPPED 11);
    - a cancel removes the account's own resting order (NOT_FOUND 9, NOT_OWNER 10);
    - a deposit (op 8 with the test faucet only, else UNKNOWN_OP; op 10, the validators' bridge deposit, always)
      carries the account's total of its asset moved in and credits total - received, raising received to the
      total; an asset's market total never passes 2^62 (15). A withdraw (op 9) takes 0 < amount <= the asset's free
      (BAD_QTY 8, 15) and adds it to sent, refused ARITHMETIC_OVERFLOW 12 if sent would pass 2^64 - 1;
    - a request's form (validate): version 0; flags, pad zero; reserved[0] only on cash ops, reserved[1..2] only on a
      withdraw; a cash op's price, qty and target zero; the market's id; ops 1, 2, 8, 9, 10; the account below
      ACCOUNTS; side 0 or 1 (a cash op's asset); price below TICKS; a limit's qty above zero, in that order.
    - the term's roll input: the lots and lots x tick of every fill between two accounts (a self fill moves nothing and
      counts for nothing), whose volume-weighted tick the term's end rolls the grid on (spot_state.roll);
    Outcomes are Book's: [status, reason, fills, filled, rested, notional]; a trade's notional is the sum of its fills'
    lots times ticks, a cash op's its credit or amount."""

    def __init__(self, lo, step, lot, accounts=ACCOUNTS, capacity=ORDERS, market=0, faucet=False):
        self.lo, self.step, self.lot = lo, step, lot
        self.capacity, self.market, self.faucet = capacity, market, faucet
        self.rows = [[0] * 6 for _ in range(accounts)]
        self.total = [0, 0]                       # base, quote
        self.levels, self.prices = {}, ([], [])   # (side, price) -> FIFO of [position, account, remaining]
        self.mine = [{} for _ in range(accounts)]  # account -> {position: (side, price, order)}
        self.orders, self.fills, self.pos = 0, [], 0
        self.roll = [0, 0]                        # the term's roll input: lots, lots x tick of fills between two accounts

    def cost(self, price):
        return self.lo + price * self.step

    def held_back(self, acct):
        """(base, quote) the account's resting orders hold back, added up from the orders themselves."""
        base = quote = 0
        for side, price, order in self.mine[acct].values():
            if side == 0:
                quote += order[2] * self.cost(price)
            else:
                base += order[2] * self.lot
        return base, quote

    def free(self, acct, asset):
        base, quote = self.held_back(acct)
        return self.rows[acct][0] - base if asset == ASSET_BASE else self.rows[acct][1] - quote

    def sums(self, acct):
        """tc.cuh CoAgg's four sums, recounted from the account's orders: bid lots, bid lots x tick, ask lots, ask lots x
        tick."""
        out = [0, 0, 0, 0]
        for side, price, order in self.mine[acct].values():
            out[2 * side] += order[2]
            out[2 * side + 1] += order[2] * price
        return out

    def apply_row(self, row):
        """One TxVector (version, op, side, flags, market, account, price, qty, pad, nonce, target, r0, r1, r2), form
        first (as validate), then the market."""
        version, op, side, flags, market, acct, price, qty, pad, _nonce, target, r0, r1, r2 = row
        self.pos += 1
        self.fills = []
        cash = op in (OP_DEPOSIT, OP_WITHDRAW, OP_BRIDGE_IN)
        if version != 0:
            reason = BAD_VERSION
        elif flags or pad or (not cash and r0) or (op != OP_WITHDRAW and (r1 or r2)) or (cash and (price or qty or target)):
            reason = BAD_FORMAT
        elif market != self.market:
            reason = BAD_MARKET
        elif op not in (OP_LIMIT, OP_CANCEL) and not cash:
            reason = UNKNOWN_OP
        elif acct >= len(self.rows):
            reason = 5
        elif side > 1:
            reason = BAD_SIDE
        elif price >= TICKS:
            reason = BAD_PRICE
        elif op == OP_LIMIT and qty == 0:
            reason = BAD_QTY
        else:
            out = [0, 0, 0, 0, 0, 0]
            if op == OP_LIMIT:
                reason = self.limit(acct, side, price, qty, out)
            elif op == OP_CANCEL:
                reason = self.cancel(acct, side, price, target, out)
            elif op == OP_WITHDRAW:
                reason = self.withdraw(acct, side, r0, out)
            else:
                reason = self.deposit(acct, side, r0, out, bridge=op == OP_BRIDGE_IN)
            if not reason:
                return out
        return [1, reason, 0, 0, 0, 0]

    def apply(self, ev):
        """('limit', acct, side, price, qty), ('cancel', acct, side, price, position), ('deposit' | 'bridge_in', acct,
        asset, total), ('withdraw', acct, asset, amount)."""
        op = {'limit': OP_LIMIT, 'cancel': OP_CANCEL, 'deposit': OP_DEPOSIT, 'bridge_in': OP_BRIDGE_IN,
              'withdraw': OP_WITHDRAW}[ev[0]]
        acct, side, x, y = (int(v) for v in ev[1:5]) if op in (OP_LIMIT, OP_CANCEL) else (int(ev[1]), int(ev[2]), int(ev[3]), 0)
        if op == OP_LIMIT:
            return self.apply_row((0, op, side, 0, self.market, acct, x, y, 0, 0, 0, 0, 0, 0))
        if op == OP_CANCEL:
            return self.apply_row((0, op, side, 0, self.market, acct, x, 0, 0, 0, y, 0, 0, 0))
        return self.apply_row((0, op, side, 0, self.market, acct, 0, 0, 0, 0, 0, x, 0, 0))

    def limit(self, acct, side, price, qty, out):
        need = qty * self.cost(price) if side == 0 else qty * self.lot
        if need > self.free(acct, ASSET_QUOTE if side == 0 else ASSET_BASE):
            return COLLATERAL_SHORT
        opp, rem = side ^ 1, qty
        while rem and self.prices[opp]:
            best = self.prices[opp][0] if opp == 1 else self.prices[opp][-1]
            if (side == 0 and best > price) or (side == 1 and best < price):
                break
            level = self.levels[(opp, best)]
            order = level[0]
            take = min(rem, order[2])
            maker = order[1]
            if maker != acct:
                self.roll[0] += take
                self.roll[1] += take * best
                buyer, seller = (acct, maker) if side == 0 else (maker, acct)
                self.rows[buyer][0] += take * self.lot
                self.rows[seller][0] -= take * self.lot
                self.rows[buyer][1] -= take * self.cost(best)
                self.rows[seller][1] += take * self.cost(best)
            self.fills.append((order[0], maker, best, take))
            order[2] -= take
            rem -= take
            out[2] += 1
            out[3] += take
            out[5] += take * best
            if not order[2]:
                level.pop(0)
                del self.mine[maker][order[0]]
                self.orders -= 1
                if not level:
                    del self.levels[(opp, best)]
                    del self.prices[opp][bisect_left(self.prices[opp], best)]
        if rem:
            if self.orders >= self.capacity:
                out[1] = CAPACITY
            else:
                level = self.levels.get((side, price))
                if level is None:
                    level = self.levels[(side, price)] = []
                    insort(self.prices[side], price)
                order = [self.pos, acct, rem]
                level.append(order)
                self.mine[acct][self.pos] = (side, price, order)
                self.orders += 1
                out[4] = rem
        return 0

    def cancel(self, acct, side, price, target, out):
        level = self.levels.get((side, price), [])
        at = next((i for i, o in enumerate(level) if o[0] == target), None)
        if at is None:
            return NOT_FOUND
        order = level[at]
        if order[1] != acct:
            return NOT_OWNER
        level.pop(at)
        del self.mine[acct][order[0]]
        self.orders -= 1
        if not level:
            del self.levels[(side, price)]
            del self.prices[side][bisect_left(self.prices[side], price)]
        out[4] = order[2]
        return 0

    def deposit(self, acct, asset, total, out, bridge):
        if not bridge and not self.faucet:
            return UNKNOWN_OP
        row = self.rows[acct]
        held, received = (0, 2) if asset == ASSET_BASE else (1, 4)
        credit = max(0, total - row[received])
        if self.total[1 - asset] + credit > TOTAL_MAX:   # self.total is (base, quote)
            return COLLATERAL_SHORT
        row[received] = max(row[received], total)
        row[held] += credit
        self.total[1 - asset] += credit
        out[5] = credit
        return 0

    def withdraw(self, acct, asset, amount, out):
        if amount == 0:
            return BAD_QTY
        if amount + self.rows[acct][3 if asset == ASSET_BASE else 5] >= 1 << 64:
            return ARITHMETIC_OVERFLOW              # the u64 sent counter would wrap (as Book's withdraw)
        if amount > self.free(acct, asset):
            return COLLATERAL_SHORT
        row = self.rows[acct]
        held, sent = (0, 3) if asset == ASSET_BASE else (1, 5)
        row[held] -= amount
        row[sent] += amount
        self.total[1 - asset] -= amount
        out[5] = amount
        return 0

    def roll_tick(self):
        """The term's volume-weighted fill tick, rounded to the nearest (ties up), over fills between two accounts; None
        with none."""
        lots, ticks = self.roll
        return (2 * ticks + lots) // (2 * lots) if lots else None

    def book(self):
        """{(side, price): [(position, account, remaining)]}, the commitment models' form."""
        return {key: [tuple(o) for o in q] for key, q in self.levels.items()}

    def market_root(self, chunked):
        """The market root of a TC_SPOT build (commitment/market.cuh): market-state/s1 over the v2 level leaves, or s2
        over the chunked v3 ones: market, executed, both totals, the grid and the roll input (lots, lots x tick: u128 as
        [low, high] words) after the label; the accounts leaf (accounts-leaf/s1) hashes 16 rows of six little-endian
        words."""
        import chunked_levels_model as v3
        import commitment_v2_model as v2
        accounts = []
        for g in range(len(self.rows) // 16):
            data = SPOT_ACCOUNTS_LEAF + struct.pack('<I', g)
            for row in self.rows[16 * g:16 * (g + 1)]:
                data += struct.pack('<qqQQQQ', *row)
            accounts.append(sha(data))
        book = self.book()
        leaf = v3.levels_leaf if chunked else v2.levels_leaf
        sides = [[leaf(side, g, book) for g in range(TICKS // 16)] for side in (0, 1)]
        lots, ticks = self.roll
        header = struct.pack('<IQQQQQQ4Q', self.market, self.pos, self.total[0], self.total[1], self.lo, self.step, self.lot,
                             lots & (1 << 64) - 1, lots >> 64, ticks & (1 << 64) - 1, ticks >> 64)
        sizes = struct.pack('<IIIII', TICKS, self.capacity, len(self.rows), 16, self.orders)
        return sha((SPOT_MARKET_S2 if chunked else SPOT_MARKET_S1) + header + sizes +
                   tree_hash(accounts) + tree_hash(sides[0]) + tree_hash(sides[1]))


# ---- The unified engine (TC_UNIFIED; the unified contract) --------------------------------
U64_MAX = (1 << 64) - 1
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
OP_ORACLE_IN, OP_MOVE = 11, 14
REQUEST_OPS = (OP_LIMIT, OP_CANCEL, OP_DEPOSIT, OP_WITHDRAW, OP_BRIDGE_IN, OP_ORACLE_IN, OP_MOVE)
CASH_OPS = (OP_DEPOSIT, OP_WITHDRAW, OP_BRIDGE_IN, OP_ORACLE_IN, OP_MOVE)
IMP_CLOSE, IMP_SETTLE, IMP_ORACLE_PRICE, IMP_CREDIT, IMP_ORACLE_OUT, IMP_HOUSE_REVENUE = 3, 4, 5, 7, 8, 9
IMP_LIST, IMP_RETIRE, IMP_ROLL = 20, 21, 22
# Contract section 4's "Fields used" column: an import's field outside its op's set is BAD_FORMAT (flags, qty and pad
# always are; the market is every op's). `side` is in the set where the op's rules name it (BAD_SIDE there). An op
# outside this table uses no field (my reading: the contract names no fields for it).
IMPORT_FIELDS = {
    IMP_CLOSE: ('target',),
    IMP_SETTLE: ('target', 'r0', 'side'),
    IMP_ORACLE_PRICE: ('target', 'r0', 'side'),
    IMP_CREDIT: ('target', 'r0', 'side'),
    IMP_ORACLE_OUT: ('account', 'target', 'r0', 'side'),
    IMP_HOUSE_REVENUE: ('account', 'target', 'r0', 'price', 'side'),
    IMP_LIST: ('side', 'account', 'price', 'nonce', 'r0', 'r1', 'r2'),
    IMP_RETIRE: (),
    IMP_ROLL: ('target',),          # the coordinator's ruling of 10 December: the import carries no grid
}
ENTRY_REQUEST, ENTRY_IMPORT, ENTRY_PLACE = 0, 1, 2
FUTURES, SPOT = 0, 1
PHASE_OPEN, PHASE_CLOSED, PHASE_FINAL = 0, 1, 2
DIR_LIVE, DIR_RETIRED = 1, 2
ASSET_USDC, ASSET_AMBA = 0, 1               # a cash op's side; also the row's index of that asset
SECTION_FULL, SECTION_BUSY, ROLL_MISMATCH = 24, 25, 26
NOT_FOUND_, NOT_OWNER_ = 9, 10
OPEN_TRANSFER_MIN = 1_000_000
CREDIT_NONE = 0xFFFFFFFF
UNIFIED_SECTIONS, UNIFIED_DIRECTORY = 8, 256  # TC_UNIFIED_SECTIONS, TC_UNIFIED_DIRECTORY defaults
# Contract 21 (TC_UNIFIED_SPOT_HOUSE, `UnifiedBook(spot_house=True)`): the house's line and target on a spot section.
IMP_HOUSE_LINE, IMP_HOUSE_TARGET = 40, 41
HOUSE_IMPORT_FIELDS = {
    IMP_HOUSE_LINE: ('account', 'target', 'r0'),                          # owner, the pool's line n, L*
    IMP_HOUSE_TARGET: ('account', 'price', 'nonce', 'target', 'r0', 'r1'),  # step_bps, band_bps, t, n, price, window_s
}
HOUSE_BPS = 10_000
METEORA_DIV = 10 ** 15                      # PRICE_SCALE (10^6) x AMBA atoms a whole AMBA (10^9)
SPOT_CENTRE = 512                           # the grid's centre tick: a first target starts there


def house_ref_cost(price, lot):
    """Contract 21.3: a Meteora sample (USDC atoms a whole AMBA x 10^6, the credit pool's price) as USDC atoms a lot of
    `lot` AMBA atoms, rounded down."""
    return price * lot // METEORA_DIV


def house_follow(base, last_t, ref, t, step_bps, window_s, band_bps):
    """Contract 21.3, the target rule (a pure function every validator computes from committed state and the import):
    the target moves from `base` toward `ref` by at most `step_bps` of `base` for each `window_s` seconds since the last
    sample (pro rata, at most one window's worth: quiet time is never banked), rounded down; frozen when `ref` is more
    than `band_bps` of the new target away from it. Returns (target', frozen')."""
    dt = min(t - last_t, window_s)
    allow = base * step_bps * dt // (HOUSE_BPS * window_s)
    new = base + max(-allow, min(allow, ref - base))
    return new, abs(ref - new) * HOUSE_BPS > band_bps * new


def house_inside(sec, side, cost):
    """Contract 21.4: a house bid costs at most min(target, ref), an ask at least max(target, ref): the lagging target
    bounds the side that would chase a move, the last sample the side that would trade against it, so a Meteora that
    moves (or is moved) only widens the house's quotes."""
    return cost <= min(sec.target, sec.ref) if side == 0 else cost >= max(sec.target, sec.ref)


class UnifiedSection:
    """One market of the unified engine (contract section 1.3): a futures or a spot section's book, positions, terms or
    grid, phase and record, credit line and oracle counters. Each account's resting orders are kept (`mine`) and every
    sum is recounted from them; nothing is kept incrementally."""

    def __init__(self, market, kind, product, expiry, words, owner):
        self.market, self.kind, self.product, self.expiry = market, kind, product, expiry
        self.words = tuple(words)               # futures (lo_value, value_per_tick, k); spot (lo, step, lot)
        self.executed = 1                       # the LIST that made it
        self.levels, self.prices = {}, ([], [])  # (side, price) -> FIFO of [position, account, remaining]
        self.mine = {}                          # account -> {position: (side, price, order)}
        self.count = 0                          # resting orders (checked against a recount)
        self.net = {}                           # account -> lots (futures)
        self.roll, self.rolls = [0, 0], 0       # spot: lots, lots x tick of fills between two accounts; ROLLs admitted
        self.phase = PHASE_OPEN
        self.record = [0, 0, 0, 0, 0]           # n, value, k, s, source
        self.owner = owner
        self.credit_limit = self.short_d = self.short_r = 0
        self.oracle_in = self.oracle_out = 0
        # Contract 21: the house's quoting target and the last Meteora sample (USDC atoms a lot), its number and time,
        # and the circuit breaker. Spot only; zero until the first HOUSE_TARGET.
        self.target = self.ref = self.ref_n = self.ref_t = self.frozen = 0

    @property
    def k(self):
        return self.words[2]

    def cost(self, price):
        """Spot: USDC a lot at tick `price`."""
        return self.words[0] + price * self.words[1]

    def sums(self, acct):
        """CoAgg's four sums recounted from the account's orders: bid lots, bid lots x tick, ask lots, ask lots x tick."""
        out = [0, 0, 0, 0]
        for side, price, order in self.mine.get(acct, {}).values():
            out[2 * side] += order[2]
            out[2 * side + 1] += order[2] * price
        return out

    def futures_req(self, n, sums):
        """k (T max(0, -n) + reserve), reserve = max(0, -bid_gain, -ask_gain) (contract section 1.4)."""
        b, sb, a, sa = sums
        bid_gain = T * min(b, max(0, -n)) - sb
        ask_gain = sa - T * max(0, a - max(0, n))
        return self.k * (T * max(0, -n) + max(0, -bid_gain, -ask_gain))

    def req(self, acct):
        """(USDC, AMBA) the account holds back here."""
        if self.kind == FUTURES:
            return self.futures_req(self.net.get(acct, 0), self.sums(acct)), 0
        b, sb, a, _ = self.sums(acct)
        lo, step, lot = self.words
        return b * lo + sb * step, a * lot

    def best(self, side):
        p = self.prices[side]
        return (p[-1] if side == 0 else p[0]) if p else None

    def book(self):
        """[(side, price, position, account, remaining)] in book order: bids then asks, price ascending, FIFO."""
        return [(side, price, *o) for side in (0, 1) for price in self.prices[side] for o in self.levels[(side, price)]]

    def rest(self, acct, side, price, qty):
        order = [self.executed, acct, qty]
        level = self.levels.get((side, price))
        if level is None:
            level = self.levels[(side, price)] = []
            insort(self.prices[side], price)
        level.append(order)
        self.mine.setdefault(acct, {})[order[0]] = (side, price, order)
        self.count += 1

    def remove(self, side, price, at):
        level = self.levels[(side, price)]
        order = level.pop(at)
        mine = self.mine[order[1]]
        del mine[order[0]]
        if not mine:
            del self.mine[order[1]]
        self.count -= 1
        if not level:
            del self.levels[(side, price)]
            del self.prices[side][bisect_left(self.prices[side], price)]
        return order

    def empty(self):
        """Empty the book: (orders, lots) it held."""
        orders, lots = self.count, sum(o[2] for q in self.levels.values() for o in q)
        self.levels, self.prices, self.mine, self.count = {}, ([], []), {}, 0
        return orders, lots

    def plan(self, side, price, qty):
        """The fills a limit would make, nothing changed: [(order, price, take)], remainder."""
        opp, rem, plan = side ^ 1, qty, []
        for p in (self.prices[opp] if opp == 1 else reversed(self.prices[opp])):
            if (side == 0 and p > price) or (side == 1 and p < price):
                break
            for order in self.levels[(opp, p)]:
                take = min(rem, order[2])
                plan.append((order, p, take))
                rem -= take
                if not rem:
                    return plan, 0
        return plan, rem


class UnifiedBook:
    """The unified engine (TC_UNIFIED): one row an account (usdc, amba and the bridge's four counters) and every market a
    section, written from the unified contract (the contract) and sharing no code with the
    CUDA sources or with Book's code paths: each account's resting orders are kept per section and every requirement is
    recounted from them (the engine's incremental req cache is checked against this honest recount).
    - what a section holds back (contract 1.4): futures k_s (T max(0, -n) + reserve) in USDC, spot B lo + SB step in USDC
      and A lot in AMBA; req_usdc and req_amba are their sums over the live sections, summed, never netted; free_usdc =
      usdc - req_usdc, free_amba = amba - req_amba;
    - two entry points (apply's `entry`): requests (LIMIT, CANCEL, DEPOSIT, WITHDRAW, BRIDGE_IN, ORACLE_IN, MOVE; form in
      section 3.1's order) and imports (CLOSE, SETTLE, ORACLE_PRICE, CREDIT, ORACLE_OUT, HOUSE_REVENUE, LIST, RETIRE,
      ROLL; section 4), plus the harness's PLACE (section 5: a rest with no check);
    - positions (section 2): an event naming a live section takes its next position (its outcome's), whatever its
      reason; one naming no live section takes 0; a LIST takes 1 of its new section when admitted, else 0. Every event
      counts in the engine's `executed`;
    - outcomes [position, status, reason, fills, filled, rested, notional]; a refusal changes nothing but the counts.
      `fills` after an event: [(maker position, maker account, price, lots)] as they happened.
    Readings where the contract is silent are marked "reading:" below; traffic/unified_fuzz.py lists them all."""

    def __init__(self, accounts=ACCOUNTS, orders=ORDERS, sections=UNIFIED_SECTIONS, directory=UNIFIED_DIRECTORY,
                 faucet=False, future_slots=None, spot_house=False):
        self.accounts, self.capacity, self.faucet = accounts, orders, faucet
        # Contract 21: a spot section may have a house (its credit owner, bound by HOUSE_LINE) with a line and a
        # target (HOUSE_TARGET). Off: ops 40 and 41 are unknown and every rule is sections 1-20's.
        self.spot_house = spot_house
        # Contract 18: at most `future_slots` live futures sections (TC_UNIFIED_FUTURE_SLOTS, default one a slot).
        self.future_slots = sections if future_slots is None else future_slots
        self.rows = [[0] * 6 for _ in range(accounts)]  # usdc, amba, usdc_received, usdc_sent, amba_received, amba_sent
        self.total = [0, 0]                            # total_usdc, total_amba
        self.executed = 0
        self.directory = []                            # [market, kind, state, slot] in listing order
        self.directory_max = directory
        self.slots = [None] * sections                 # the live sections by slot
        self.final = {}                                # retired market -> {form: its final root} (contract 13)
        self.fills, self.amount = [], 0

    # ---- reads --------------------------------------------------------------------------------------------------
    def genesis(self, acct, usdc, amba=0):
        self.rows[acct][0] += usdc
        self.rows[acct][1] += amba
        self.total[0] += usdc
        self.total[1] += amba

    def section(self, market):
        """The live section with this market id, or None."""
        for sec in self.slots:
            if sec is not None and sec.market == market:
                return sec
        return None

    def live_sections(self):
        """The live sections in directory order."""
        return [self.slots[slot] for _, _, state, slot in self.directory if state == DIR_LIVE]

    def req_usdc(self, acct):
        return sum(sec.req(acct)[0] for sec in self.slots if sec is not None)

    def req_amba(self, acct):
        return sum(sec.req(acct)[1] for sec in self.slots if sec is not None)

    def free_usdc(self, acct):
        return self.rows[acct][0] - self.req_usdc(acct)

    def free_amba(self, acct):
        return self.rows[acct][1] - self.req_amba(acct)

    def free(self, acct, asset):
        return self.free_usdc(acct) if asset == ASSET_USDC else self.free_amba(acct)

    def owner_of(self, acct):
        """The live section whose credit owner the account is, or None (LIST keeps it to one)."""
        for sec in self.slots:
            if sec is not None and sec.owner == acct:
                return sec
        return None

    def footprint(self, acct):
        """Whether the account holds a position or a resting order in any live section."""
        return any(sec.net.get(acct, 0) or acct in sec.mine for sec in self.slots if sec is not None)

    def house_revenue(self, sec):
        """Contract section 4: max(0, usdc - credit_limit - max(0, usdc_received - usdc_sent)) of the owner's row; 0 with
        no owner or after a short settlement."""
        if sec.owner == CREDIT_NONE or sec.short_d:
            return 0
        usdc, _, received, sent = self.rows[sec.owner][:4]
        return max(0, usdc - sec.credit_limit - max(0, received - sent))

    # ---- events -------------------------------------------------------------------------------------------------
    def apply(self, entry, tx):
        """One event: `entry` 0 request, 1 import, 2 PLACE; `tx` a TxVector (version, op, side, flags, market, account,
        price, qty, pad, nonce, target, r0, r1, r2). Returns [position, status, reason, fills, filled, rested,
        notional]; self.fills holds its fill records."""
        self.executed += 1
        self.fills, self.amount = [], 0
        out = [0, 0, 0, 0, 0, 0]                       # status reason fills filled rested notional
        market, op = tx[4], tx[1]
        if entry == ENTRY_IMPORT and op == IMP_LIST:
            reason = self.list_(tx, out)
            position = 1 if not reason else 0
        else:
            sec = self.section(market)
            position = 0
            if sec is not None:
                sec.executed += 1
                position = sec.executed
            if entry == ENTRY_REQUEST:
                reason = self.request(sec, tx, out)
            elif entry == ENTRY_IMPORT:
                reason = self.import_(sec, tx, out)
            elif entry == ENTRY_PLACE:
                reason = self.place(sec, tx, out)
            else:
                raise ValueError(f'entry {entry}')
        if reason:
            self.fills = []
            return [position, 1, reason, 0, 0, 0, 0]
        return [position] + out

    def request(self, sec, tx, out):
        version, op, side, flags, _, acct, price, qty, pad, _, target, r0, r1, r2 = tx
        cash = op in CASH_OPS
        if version:
            return BAD_VERSION
        if (flags or pad or (not cash and r0) or (op not in (OP_WITHDRAW, OP_MOVE) and r1) or
                (op != OP_WITHDRAW and r2) or (cash and (price or qty)) or (cash and op != OP_MOVE and target) or
                (op == OP_ORACLE_IN and side) or (op == OP_MOVE and target >= 1 << 32) or
                (op == OP_MOVE and r1 and r1 & 7 != 1)):
            return BAD_FORMAT
        if sec is None:
            return BAD_MARKET
        if op not in REQUEST_OPS or (op == OP_ORACLE_IN and sec.kind == SPOT):
            return UNKNOWN_OP
        if acct >= self.accounts:
            return BAD_ACCOUNT
        if side > 1:
            return BAD_SIDE
        if price >= TICKS:
            return BAD_PRICE
        if op == OP_LIMIT and qty == 0:
            return BAD_QTY
        if op in (OP_LIMIT, OP_CANCEL):
            if sec.kind == FUTURES and sec.phase != PHASE_OPEN:
                return MARKET_CLOSED
            if op == OP_CANCEL:
                return self.cancel(sec, acct, side, price, target, out)
            house = self.owner_of(acct)
            if self.spot_house and house is sec and sec.kind == SPOT:
                return self.house_limit(sec, acct, side, price, qty, out)
            if house is not None and (house is not sec or sec.credit_limit > 0):
                return CREDIT_OWNER          # a house row trades only in its own section, and there not while it borrows
            if sec.kind == FUTURES:
                return self.futures_limit(sec, acct, side, price, qty, out)
            return self.spot_limit(sec, acct, side, price, qty, out)
        if op == OP_DEPOSIT:
            if not self.faucet:
                return UNKNOWN_OP
            return self.bridge_in(acct, side, r0, out)
        if op == OP_BRIDGE_IN:
            return self.bridge_in(acct, side, r0, out)
        if op == OP_WITHDRAW:
            return self.withdraw(acct, side, r0, out)
        if op == OP_MOVE:
            return self.move(acct, side, r0, target, r1, out)
        return self.oracle_in(sec, acct, r0, out)

    def cancel(self, sec, acct, side, price, position, out):
        level = sec.levels.get((side, price), [])
        at = next((i for i, o in enumerate(level) if o[0] == position), None)
        if at is None:
            return NOT_FOUND_
        if level[at][1] != acct:
            return NOT_OWNER_
        out[4] = sec.remove(side, price, at)[2]
        return 0

    def futures_after(self, sec, acct, side, price, qty):
        """The taker's after-state of a futures limit (contract 3.2 item 4), nothing changed: (plan, remainder, rests,
        n', usdc', req_s')."""
        plan, rem = sec.plan(side, price, qty)
        freed = sum(1 for order, _, take in plan if take == order[2])
        rests = rem > 0 and sec.count - freed < self.capacity
        n, usdc = sec.net.get(acct, 0), self.rows[acct][0]
        took = {}
        for order, p, take in plan:
            if order[1] == acct:
                took[order[0]] = take                  # a self fill: its own order shrinks, nothing moves
            else:
                lots = take if side == 0 else -take
                n += lots
                usdc -= sec.k * lots * p
        sums = [0, 0, 0, 0]
        for position, (s, p, order) in sec.mine.get(acct, {}).items():
            left = order[2] - took.get(position, 0)
            sums[2 * s] += left
            sums[2 * s + 1] += left * p
        if rests:
            sums[2 * side] += rem
            sums[2 * side + 1] += rem * price
        return plan, rem, rests, n, usdc, sec.futures_req(n, sums)

    def futures_free_after(self, sec, acct, side, price, qty):
        """The taker's engine-wide free after the limit, or None when n' or usdc' leaves i64 (for the fuzz's edges)."""
        _, _, _, n, usdc, req = self.futures_after(sec, acct, side, price, qty)
        if not (I64_MIN <= n <= I64_MAX and I64_MIN <= usdc <= I64_MAX):
            return None
        return usdc - (self.req_usdc(acct) - sec.req(acct)[0] + req)

    def futures_limit(self, sec, acct, side, price, qty, out):
        plan, rem, rests, n, usdc, req = self.futures_after(sec, acct, side, price, qty)
        if not (I64_MIN <= n <= I64_MAX and I64_MIN <= usdc <= I64_MAX):
            return ARITHMETIC_OVERFLOW
        if usdc - (self.req_usdc(acct) - sec.req(acct)[0] + req) < 0:
            return COLLATERAL_SHORT
        k, opp = sec.k, side ^ 1
        for order, p, take in plan:
            maker = order[1]
            if maker != acct:
                lots = take if side == 0 else -take   # the taker's lots; the maker takes the other side
                sec.net[maker] = sec.net.get(maker, 0) - lots
                self.rows[maker][0] += k * lots * p
            order[2] -= take
            self.fills.append((order[0], maker, p, take))
            out[2] += 1
            out[3] += take
            out[5] += take * p
            if not order[2]:
                sec.remove(opp, p, 0)               # fills take each level front to back
        sec.net[acct] = n
        self.rows[acct][0] = usdc
        self.rest_rem(sec, acct, side, price, rem, rests, out)
        return 0

    def rest_rem(self, sec, acct, side, price, rem, rests, out):
        if rem:
            if rests:
                sec.rest(acct, side, price, rem)
                out[4] = rem
            else:
                out[1] = CAPACITY                   # accepted: no slot for the rest (REMAINDER_DROPPED)

    def spot_limit(self, sec, acct, side, price, qty, out):
        need = qty * sec.cost(price) if side == 0 else qty * sec.words[2]
        if need > self.free(acct, ASSET_USDC if side == 0 else ASSET_AMBA):
            return COLLATERAL_SHORT
        plan, rem = sec.plan(side, price, qty)
        lot, opp = sec.words[2], side ^ 1
        for order, p, take in plan:
            maker = order[1]
            if maker != acct:
                sec.roll[0] += take
                sec.roll[1] += take * p
                buyer, seller = (acct, maker) if side == 0 else (maker, acct)
                self.rows[buyer][1] += take * lot
                self.rows[seller][1] -= take * lot
                self.rows[buyer][0] -= take * sec.cost(p)
                self.rows[seller][0] += take * sec.cost(p)
            order[2] -= take
            self.fills.append((order[0], maker, p, take))
            out[2] += 1
            out[3] += take
            out[5] += take * p
            if not order[2]:
                sec.remove(opp, p, 0)
        self.rest_rem(sec, acct, side, price, rem, rem > 0 and sec.count < self.capacity, out)
        return 0

    def house_limit(self, sec, acct, side, price, qty, out):
        """Contract 21.4: the spot house's own LIMIT, whatever its line: a maker only (a LIMIT that would cross is
        CREDIT_OWNER), a bid costing at most min(target, ref) and an ask at least max(target, ref) (else CREDIT_OWNER),
        funded from the frees (a bid from its own cash, free_usdc - credit_limit, while the breaker holds). It never
        fills, so it moves nothing but the book."""
        other = sec.best(side ^ 1)
        if other is not None and (other <= price if side == 0 else other >= price):
            return CREDIT_OWNER
        cost = sec.cost(price)
        if not house_inside(sec, side, cost):
            return CREDIT_OWNER
        if side == 0:
            need, free = qty * cost, self.free_usdc(acct) - (sec.credit_limit if sec.frozen else 0)
        else:
            need, free = qty * sec.words[2], self.free_amba(acct)
        if need > free:
            return COLLATERAL_SHORT
        self.rest_rem(sec, acct, side, price, qty, sec.count < self.capacity, out)
        return 0

    def bridge_in(self, acct, asset, total, out):
        row = self.rows[acct]
        received = 2 + 2 * asset
        credit = max(0, total - row[received])
        if self.total[asset] + credit > TOTAL_MAX:
            return COLLATERAL_SHORT
        row[received] = max(row[received], total)
        row[asset] += credit
        self.total[asset] += credit
        out[5] = credit
        return 0

    def withdraw(self, acct, asset, amount, out):
        row = self.rows[acct]
        sent = 3 + 2 * asset
        if amount == 0:
            return BAD_QTY
        if row[sent] + amount > U64_MAX:
            return ARITHMETIC_OVERFLOW
        free = self.free(acct, asset)
        house = self.owner_of(acct)
        if amount > free or (asset == ASSET_USDC and house is not None and house.credit_limit > 0 and
                             amount > free - house.credit_limit):
            return COLLATERAL_SHORT
        if asset == ASSET_AMBA and house is not None and house.kind == SPOT and row[0] < house.credit_limit:
            return COLLATERAL_SHORT                 # contract 21.4: no AMBA leaves the spot house while it has drawn
        row[asset] -= amount
        row[sent] += amount
        self.total[asset] -= amount
        out[5] = amount
        return 0

    def move(self, acct, asset, amount, dest, tag, out):
        if amount == 0:
            return BAD_QTY
        if dest >= self.accounts or dest == acct:
            return BAD_ACCOUNT
        if tag:
            if asset == ASSET_AMBA:
                return BAD_SIDE
            if amount < OPEN_TRANSFER_MIN:
                return BAD_QTY
        if self.owner_of(acct) is not None or self.owner_of(dest) is not None:
            return CREDIT_OWNER
        if amount > self.free(acct, asset):
            return COLLATERAL_SHORT
        self.rows[acct][asset] -= amount
        self.rows[dest][asset] += amount
        out[5] = amount
        return 0

    def oracle_in(self, sec, acct, amount, out):
        if sec.phase != PHASE_OPEN:
            return MARKET_CLOSED
        if amount == 0:
            return BAD_QTY
        if self.owner_of(acct) is not None:
            return CREDIT_OWNER
        if amount > self.free_usdc(acct) or sec.oracle_in + amount > U64_MAX:
            return COLLATERAL_SHORT
        self.rows[acct][0] -= amount
        self.total[0] -= amount
        sec.oracle_in += amount
        out[5] = amount
        return 0

    # ---- imports ------------------------------------------------------------------------------------------------
    def import_form(self, tx):
        version, op, side, flags, _, acct, price, qty, pad, nonce, target, r0, r1, r2 = tx
        if version:
            return BAD_VERSION
        used = IMPORT_FIELDS.get(op, ()) or (HOUSE_IMPORT_FIELDS.get(op, ()) if self.spot_house else ())
        fields = dict(side=side, account=acct, price=price, nonce=nonce, target=target, r0=r0, r1=r1, r2=r2)
        if flags or qty or pad or any(v for name, v in fields.items() if name not in used):
            return BAD_FORMAT
        return 0

    def import_(self, sec, tx, out):
        _, op, side, _, _, acct, price, _, _, _, target, r0, r1, r2 = tx
        reason = self.import_form(tx)
        if reason:
            return reason
        if sec is None:
            return BAD_MARKET
        if self.spot_house and op in HOUSE_IMPORT_FIELDS:
            if sec.kind != SPOT:
                return UNKNOWN_OP                   # contract 21: the house's line and target are spot imports
            if op == IMP_HOUSE_LINE:
                return self.house_line(sec, acct, r0, out)
            return self.house_target(sec, tx, out)
        if op not in IMPORT_FIELDS or (sec.kind == SPOT) != (op == IMP_ROLL):
            return UNKNOWN_OP                       # spot takes only ROLL; futures every import but ROLL
        if op == IMP_ROLL:
            return self.roll_(sec, target, out)
        if op == IMP_RETIRE:
            if (sec.phase != PHASE_FINAL or sec.count or sec.oracle_in != sec.oracle_out or sec.credit_limit or
                    sec.short_d):
                return SECTION_BUSY
            # The final root (contract 13): the section as RETIRE leaves it, its last position taken, in each form.
            if self.sizes().committable:
                self.final[sec.market] = {form: UC.section_root(form, self.section_view(sec), self.sizes())
                                          for form in UC.FORMS}
            self.slots[self.slots.index(sec)] = None
            for entry in self.directory:
                if entry[0] == sec.market:
                    entry[2] = DIR_RETIRED            # reading: the entry keeps the slot it last occupied
            return 0
        if op == IMP_CLOSE:
            if sec.phase != PHASE_OPEN:
                return MARKET_CLOSED
            out[4], out[5] = sec.empty()
            sec.phase, sec.record[0] = PHASE_CLOSED, target
            return 0
        if op == IMP_ORACLE_PRICE:
            if side:
                return BAD_SIDE
            return MARKET_CLOSED if sec.phase != PHASE_OPEN else 0
        if op == IMP_SETTLE:
            if side > 1:
                return BAD_SIDE
            if sec.phase == PHASE_FINAL:
                return MARKET_CLOSED
            return self.settle(sec, target, r0, side, out)
        if side:
            return BAD_SIDE
        if op == IMP_CREDIT:
            if sec.phase == PHASE_FINAL:
                return MARKET_CLOSED
            if sec.owner == CREDIT_NONE:
                return BAD_ACCOUNT
            line = max(r0, sec.credit_limit - self.free_usdc(sec.owner))
            if line > TOTAL_MAX or self.total[0] + line - sec.credit_limit > TOTAL_MAX:
                return COLLATERAL_SHORT
            self.rows[sec.owner][0] += line - sec.credit_limit
            self.total[0] += line - sec.credit_limit
            sec.credit_limit = out[5] = line
            return 0
        if op == IMP_ORACLE_OUT:
            if acct >= self.accounts:
                return BAD_ACCOUNT
            if r0 == 0:
                return BAD_QTY
            if target < r0 or target - r0 != sec.oracle_out or target > sec.oracle_in:
                return ORACLE_OUT_ORDER
            if self.total[0] + r0 > TOTAL_MAX:
                return COLLATERAL_SHORT
            self.rows[acct][0] += r0
            self.total[0] += r0
            sec.oracle_out, out[5] = target, r0
            return 0
        # HOUSE_REVENUE
        if sec.owner == CREDIT_NONE or acct != sec.owner:
            return BAD_ACCOUNT
        if r0 == 0:
            return BAD_QTY
        dest = sec if price == 0 else self.section(price)
        if dest is None or dest.kind != FUTURES:
            return BAD_MARKET
        if (sec.phase != PHASE_FINAL or r0 != self.house_revenue(sec) or dest.oracle_in + r0 > U64_MAX or
                target != dest.oracle_in + r0):
            return ORACLE_OUT_ORDER
        self.rows[acct][0] -= r0
        self.total[0] -= r0
        dest.oracle_in, out[5] = target, r0
        return 0

    def house_line(self, sec, acct, wanted, out):
        """Contract 21.3, HOUSE_LINE: the futures CREDIT's rule on a spot section, the owner named. The first line binds
        the owner (LIST's owner checks: not another live section's, no position or resting order in any live section).
        L' = max(L*, L - free_usdc(owner)); while the breaker holds the line does not rise: max(min(L*, L), L - free)."""
        if acct >= self.accounts:
            return BAD_ACCOUNT
        if sec.owner == CREDIT_NONE:
            if self.owner_of(acct) is not None or self.footprint(acct):
                return BAD_ACCOUNT
        elif acct != sec.owner:
            return BAD_ACCOUNT
        free = self.free_usdc(acct)
        line = max(min(wanted, sec.credit_limit) if sec.frozen else wanted, sec.credit_limit - free)
        if line > TOTAL_MAX or self.total[0] + line - sec.credit_limit > TOTAL_MAX:
            return COLLATERAL_SHORT
        sec.owner = acct
        self.rows[acct][0] += line - sec.credit_limit
        self.total[0] += line - sec.credit_limit
        sec.credit_limit = out[5] = line
        return 0

    def house_target(self, sec, tx, out):
        """Contract 21.3, HOUSE_TARGET: a Meteora sample moves the house's target by the rule (house_follow); then the
        house's resting orders no longer inside (house_inside: bids above min(target, ref), asks below max(target, ref))
        are removed (their holds return), and, when the breaker trips (frozen 0 -> 1), every resting bid of the house.
        `rested` = orders removed, `notional` = their lots."""
        _, _, _, _, _, step_bps, band_bps, _, _, t, n, price, window_s, _ = tx
        if n <= sec.ref_n or t < sec.ref_t:
            return ORACLE_OUT_ORDER
        ref = house_ref_cost(price, sec.words[2])
        if price == 0 or not 1 <= ref <= TOTAL_MAX or not 1 <= window_s < 1 << 32:
            return BAD_PRICE
        base = sec.target or sec.cost(SPOT_CENTRE)
        target, frozen = house_follow(base, sec.ref_t, ref, t, step_bps, window_s, band_bps)
        trip = frozen and not sec.frozen
        sec.target, sec.frozen, sec.ref, sec.ref_n, sec.ref_t = target, int(frozen), ref, n, t
        if sec.owner != CREDIT_NONE:
            for position, (side, price_, order) in sorted(sec.mine.get(sec.owner, {}).items()):
                if (side == 0 and trip) or not house_inside(sec, side, sec.cost(price_)):
                    level = sec.levels[(side, price_)]
                    out[4] += 1
                    out[5] += sec.remove(side, price_, level.index(order))[2]
        return 0

    def settle(self, sec, n, value, source, out):
        lo_value, vpt, k = sec.words
        s = 0 if value <= lo_value else min((value - lo_value) * k // vpt, T * k)
        out[4], out[5] = sec.empty()
        for acct, lots in sec.net.items():
            self.rows[acct][0] += lots * s
        sec.net = {}
        sec.record = [n, value, k, s, source]
        sec.phase = PHASE_FINAL
        if sec.owner != CREDIT_NONE:
            row, line = self.rows[sec.owner], sec.credit_limit
            paid = row[0]
            if paid >= line:
                row[0] = paid - line
                self.total[0] -= line
            else:
                row[0] = 0
                self.total[0] -= paid
                sec.short_d, sec.short_r = line - paid, self.total[0]
                out[2], out[3] = sec.short_d & 0xFFFFFFFF, sec.short_d >> 32
        sec.credit_limit = 0
        return 0

    def roll_(self, sec, number, out):
        """Contract 4 (the ROLL ruling of 10 December): the import names the section's next roll number; the grid is the
        rule's (spot_state.roll) on the section's grid and roll input as the ROLL applies."""
        import spot_state
        if number != sec.rolls + 1:
            return ROLL_MISMATCH
        new, _, _ = spot_state.roll(sec.words, sec.roll, [])
        lo, step, lot = sec.words
        old = sec.levels
        sec.levels, sec.prices = {}, ([], [])
        for (side, price), level in sorted(old.items()):
            tick = spot_state.tick_of(new, lo + price * step)
            if tick is None:                          # the new grid has no tick of this cost: removed, its hold returns
                for order in level:
                    out[4] += 1
                    out[5] += order[2]
                    mine = sec.mine[order[1]]
                    del mine[order[0]]
                    if not mine:
                        del sec.mine[order[1]]
                    sec.count -= 1
                continue
            sec.levels[(side, tick)] = level          # the same orders in the same order: positions and FIFO kept
            insort(sec.prices[side], tick)
            for order in level:
                sec.mine[order[1]][order[0]] = (side, tick, order)
        sec.words = tuple(new)
        sec.roll, sec.rolls = [0, 0], sec.rolls + 1
        return 0

    def list_(self, tx, out):
        _, _, kind, _, market, owner, product, _, _, expiry, _, r0, r1, r2 = tx
        reason = self.import_form(tx)
        if reason:
            return reason
        if market == 0 or any(entry[0] == market for entry in self.directory):
            return BAD_MARKET
        if kind > 1:
            return BAD_SIDE
        if None not in self.slots or len(self.directory) >= self.directory_max:
            return SECTION_FULL
        if kind == FUTURES and sum(1 for sec in self.slots if sec is not None and sec.kind == FUTURES) >= \
                self.future_slots:
            return SECTION_FULL                       # contract 18: no futures slot free
        if kind == FUTURES and (r1 == 0 or r2 == 0 or r2 > 1 << 32):
            return BAD_PRICE
        if kind == SPOT and not (r1 >= 1 and 1 <= r2 <= TOTAL_MAX and r0 <= TOTAL_MAX and r1 <= (TOTAL_MAX - r0) // T):
            return BAD_PRICE                          # tc/market.cuh spot_grid_valid
        if owner != CREDIT_NONE and (owner >= self.accounts or kind == SPOT or self.owner_of(owner) is not None or
                                     self.footprint(owner)):
            return BAD_ACCOUNT
        slot = self.slots.index(None)                 # reading: the lowest free slot
        self.slots[slot] = UnifiedSection(market, kind, product, expiry, (r0, r1, r2), owner)
        self.directory.append([market, kind, DIR_LIVE, slot])
        return 0

    def place(self, sec, tx, out):
        """The harness's PLACE (contract section 5): a rest with no check and no crossing. Readings: the request form's
        order (BAD_MARKET, BAD_ACCOUNT, BAD_SIDE, BAD_PRICE for a price off the grid, BAD_QTY), then BAD_PRICE when it
        would cross; admitted, its outcome is a rest's (status 0, rested = qty). Never on a full book (the fuzz keeps
        to that)."""
        _, _, side, _, _, acct, price, qty, _, _, _, _, _, _ = tx
        if sec is None:
            return BAD_MARKET
        if acct >= self.accounts:
            return BAD_ACCOUNT
        if side > 1:
            return BAD_SIDE
        if price >= TICKS:
            return BAD_PRICE
        if qty == 0:
            return BAD_QTY
        other = sec.best(side ^ 1)
        if other is not None and (other <= price if side == 0 else other >= price):
            return BAD_PRICE
        assert sec.count < self.capacity, 'PLACE on a full book'
        sec.rest(acct, side, price, qty)
        out[4] = qty
        return 0

    # ---- the commitments (contract section 13: pinned/bundle/driver/unified_commitment_model.py) --------------------
    def sizes(self):
        return UC.Sizes(TICKS, self.capacity, self.accounts, len(self.slots), self.directory_max)

    def section_view(self, sec):
        """A live section's committed words, book and positions as the commitment model takes them (the ranges' words
        are zero: U1 has none; with spot_house the house's five words, contract 21.6, and a spot section's house)."""
        n, value, k, s, source = sec.record
        return UC.Section(
            market=sec.market, kind=sec.kind, executed=sec.executed, product=sec.product, expiry=sec.expiry,
            words=tuple(sec.words), roll_lots=sec.roll[0], roll_ticks=sec.roll[1], rolls=sec.rolls, phase=sec.phase,
            source=source, n=n, value=value, k=k, s=s,
            credit_owner=sec.owner if sec.kind == FUTURES or self.spot_house else CREDIT_NONE,
            credit_limit=sec.credit_limit,
            short_d=sec.short_d, short_r=sec.short_r, oracle_in=sec.oracle_in, oracle_out=sec.oracle_out,
            house=(sec.target, sec.ref, sec.ref_n, sec.ref_t, sec.frozen) if self.spot_house else None,
            book={key: [tuple(o) for o in q] for key, q in sec.levels.items()},
            positions={a: (lots, 0) for a, lots in sec.net.items() if lots})

    def engine_root(self, form):
        """The engine's commitment in form 'u1' or 'u2' (contract 13): a unified_commitment_model.View, whose `root`,
        `accounts` and `sections_root` are the engine root and its two parts, and whose row_proof and position_proof
        give the proofs."""
        directory = []
        for market, kind, state, slot in self.directory:
            if state == DIR_LIVE:
                directory.append(UC.Entry(market, kind, state, self.section_view(self.slots[slot])))
            else:
                directory.append(UC.Entry(market, kind, state, final=self.final[market][form]))
        engine = UC.Engine(self.executed, self.total[0], self.total[1], int(self.faucet),
                           [tuple(row) for row in self.rows], directory, self.sizes())
        return UC.engine_root(form, engine)

    # ---- the checkpoint (contract section 5) ------------------------------------------------------------------------
    def checkpoint(self, watch):
        """Every word of the harness checkpoint but `flags`, as [(name, value)] in its order (signed words as Python
        ints, u128 roll input as its [low, high] u64 words)."""
        mask = U64_MAX
        live = self.live_sections()
        w = [('after', self.executed), ('sections', len(live)), ('executed', self.executed),
             ('total_usdc', self.total[0]), ('total_amba', self.total[1]), ('directory', len(self.directory))]
        for i, (market, kind, state, slot) in enumerate(self.directory):
            w += [(f'dir[{i}].market', market), (f'dir[{i}].kind', kind), (f'dir[{i}].state', state),
                  (f'dir[{i}].slot', slot)]
        for sec in live:
            at = f'section {sec.market}'
            lots, ticks = sec.roll
            w += [(f'{at} market', sec.market), (f'{at} kind', sec.kind), (f'{at} executed', sec.executed),
                  (f'{at} live', sec.count), (f'{at} phase', sec.phase), (f'{at} product', sec.product),
                  (f'{at} expiry', sec.expiry)]
            w += [(f'{at} {name}', v) for name, v in zip(('lo_value', 'value_per_tick', 'k') if sec.kind == FUTURES
                                                          else ('lo', 'step', 'lot'), sec.words)]
            w += [(f'{at} roll lots low', lots & mask), (f'{at} roll lots high', lots >> 64),
                  (f'{at} roll ticks low', ticks & mask), (f'{at} roll ticks high', ticks >> 64),
                  (f'{at} rolls', sec.rolls)]
            w += [(f'{at} record {name}', v) for name, v in zip(('n', 'value', 'k', 's', 'source'), sec.record)]
            w += [(f'{at} credit_owner', sec.owner if sec.kind == FUTURES or self.spot_house else CREDIT_NONE),
                  (f'{at} credit_limit', sec.credit_limit), (f'{at} short_d', sec.short_d),
                  (f'{at} short_r', sec.short_r), (f'{at} oracle_in', sec.oracle_in),
                  (f'{at} oracle_out', sec.oracle_out)]
            if self.spot_house:                       # contract 21.6: the house block, every section (futures zero)
                w += [(f'{at} {name}', getattr(sec, name)) for name in ('target', 'ref', 'ref_n', 'ref_t', 'frozen')]
            for a in range(watch):
                w.append((f'{at} account {a} net_lots', sec.net.get(a, 0)))
                w += [(f'{at} account {a} agg {name}', v) for name, v in zip(('B', 'SB', 'A', 'SA'), sec.sums(a))]
            for i, order in enumerate(sec.book()):
                w += [(f'{at} order {i} {name}', v) for name, v in
                      zip(('side', 'price', 'position', 'account', 'remaining'), order)]
        for a in range(watch):
            row = self.rows[a]
            w += [(f'account {a} {name}', v) for name, v in
                  zip(('usdc', 'amba', 'usdc_received', 'usdc_sent', 'amba_received', 'amba_sent'), row)]
            w += [(f'account {a} req_usdc', self.req_usdc(a)), (f'account {a} req_amba', self.req_amba(a))]
        return w

    def invariants(self):
        """Contract 1.4's invariants and the book's structure, on this state; [] when all hold, else what failed."""
        bad = []
        if sum(r[0] for r in self.rows) != self.total[0] or sum(r[1] for r in self.rows) != self.total[1]:
            bad.append('the rows do not sum to the totals')
        if not (0 <= self.total[0] <= TOTAL_MAX and 0 <= self.total[1] <= TOTAL_MAX):
            bad.append('a total outside 0..2^62')
        for a, row in enumerate(self.rows):
            if row[0] < 0 or row[1] < 0:
                bad.append(f'account {a}: a negative balance {row[:2]}')
            if self.free_usdc(a) < 0 or self.free_amba(a) < 0:
                bad.append(f'account {a}: a negative free ({self.free_usdc(a)}, {self.free_amba(a)})')
        live = [entry for entry in self.directory if entry[2] == DIR_LIVE]
        if sorted(e[3] for e in live) != sorted(i for i, s in enumerate(self.slots) if s is not None) or \
                any(self.slots[e[3]].market != e[0] for e in live) or len({e[0] for e in self.directory}) != len(self.directory):
            bad.append('the directory and the slots disagree')
        for sec in self.slots:
            if sec is None:
                continue
            if sec.kind == FUTURES and sum(sec.net.values()) != 0:
                bad.append(f'section {sec.market}: positions do not sum to 0')
            if sec.kind == SPOT and any(sec.net.values()):
                bad.append(f'section {sec.market}: a spot position')
            book = sec.book()
            if len(book) != sec.count or sec.count > self.capacity:
                bad.append(f'section {sec.market}: live {sec.count} for {len(book)} orders')
            if any(o[4] <= 0 or not 0 < o[2] <= sec.executed or o[3] >= self.accounts for o in book) or \
                    len({o[2] for o in book}) != len(book):
                bad.append(f'section {sec.market}: an order out of form')
            bid, ask = sec.best(0), sec.best(1)
            if bid is not None and ask is not None and bid >= ask:
                bad.append(f'section {sec.market}: the book is crossed ({bid} >= {ask})')
            index = sorted((o[0], side, price, o[1]) for side, price, o in
                           ((s, p, o) for m in sec.mine.values() for s, p, o in m.values()))
            if index != sorted((o[2], o[0], o[1], o[3]) for o in book):
                bad.append(f'section {sec.market}: the per-account index differs from the book')
            if sec.kind == FUTURES and sec.phase != PHASE_OPEN and sec.count:
                bad.append(f'section {sec.market}: orders rest in a closed section')
            if self.spot_house and sec.kind == SPOT and sec.owner != CREDIT_NONE:
                # contract 21.5: the house's bids cost at most min(target, ref), its asks at least max(target, ref)
                for side, price, _ in sec.mine.get(sec.owner, {}).values():
                    if not house_inside(sec, side, sec.cost(price)):
                        bad.append(f'section {sec.market}: a house order outside the target ({side}, {price})')
            if sec.kind == FUTURES and any((sec.target, sec.ref, sec.ref_n, sec.ref_t, sec.frozen)):
                bad.append(f'section {sec.market}: house words on a futures section')
        return bad


# ---- checks (host only) ----------------------------------------------------------------------------------------
def check_vectors(path):
    """Every case of the collateral rulebook vectors."""
    k = vpt = lo = None
    cases = events = 0
    for line in path.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        w = line.split()
        if w[0] == 'terms':
            k, vpt, lo = map(int, w[1:])
        elif w[0] == 'case':
            name, m = w[1], Book(k, vpt, lo, int(w[2]), int(w[3]))
            cases += 1
        elif w[0] == 'genesis':
            m.rows[int(w[1])][1] += int(w[2])
            m.total += int(w[2])
        elif w[0] == 'ev':
            bar = w.index('|')
            got = m.apply(w[1:bar])
            assert got == [int(x) for x in w[bar + 1:]], f'{name}: {line}: got {got}'
            events += 1
        elif w[0] == 'row':
            i = int(w[1])
            assert m.rows[i] + m.agg[i] + [m.free(i)] == [int(x) for x in w[2:]], f'{name}: row {i}'
        elif w[0] == 'end':
            pass  # state hash format of the reference model; rows and outcomes above are checked
    return cases, events


def rest(book, acct, side, price, qty):
    """A resting order of `acct` placed with no check, as a WORM_PLACE quote leaves the book (worm_events.apply): the
    credit vectors' way to give the owner quotes beyond its own cash."""
    book.pos += 1
    level = book.levels.get((side, price))
    if level is None:
        level = book.levels[(side, price)] = []
        insort(book.prices[side], price)
    level.append([book.pos, acct, qty])
    book.orders += 1
    book.agg[acct][2 * side] += qty
    book.agg[acct][2 * side + 1] += qty * price


def check_oracle_cash():
    """Oracle cash's rules (docs/oracle.md), every expectation computed by hand in the
    comments: into the oracle (free cash only, not the credit owner's, Open only, nothing of the bridge's counters),
    payouts exactly in order and never more out than in, a payout after settlement, the total conserved."""
    cases = 0

    def ev(book, event, want, **state):
        nonlocal cases
        got = book.apply(event)
        assert got == want, f'oracle cash: {event}: got {got}, want {want}'
        for name, value in state.items():
            have = book.total if name == 'total' else book.rows[int(name[3:])][1] if name.startswith('row') else \
                book.rows[int(name[2:])][2:] if name.startswith('sr') else getattr(book, name)
            assert have == value, f'oracle cash: {event}: {name} {have}, want {value}'
        cases += 1

    # k = 2 a tick, value = tick. Accounts 1 and 2 hold 10,000 each; account 3 is the credit owner with 5,000.
    b = Book(2, 1, 0, accounts=4, capacity=24)
    for a, amount in ((1, 10000), (2, 10000), (3, 5000)):
        b.rows[a][1] = amount
    b.total, b.credit_owner = 25000, 3
    ev(b, ('oracle_in', 1, 0), [1, 8, 0, 0, 0, 0])                                  # nothing: BAD_QTY
    ev(b, ('oracle_in', 1, 10001), [1, COLLATERAL_SHORT, 0, 0, 0, 0])               # past its free cash
    ev(b, ('oracle_in', 3, 10), [1, CREDIT_OWNER, 0, 0, 0, 0])                      # the credit owner moves none
    ev(b, ('oracle_in', 9, 10), [1, BAD_ACCOUNT, 0, 0, 0, 0])                       # no such account
    # 3,000 in: row 7,000, total 22,000, oracle_in 3,000; the bridge's counters (sent, received) untouched
    ev(b, ('oracle_in', 1, 3000), [0, 0, 0, 0, 0, 3000], row1=7000, total=22000, oracle_in=3000, sr1=[0, 0])
    ev(b, ('oracle_in', 2, 1000), [0, 0, 0, 0, 0, 1000], row2=9000, total=21000, oracle_in=4000)
    # A resting bid of 2 lots at 1,000 reserves 2 * 2 * 1,000 = 4,000 of account 2's 9,000: free 5,000
    rest(b, 2, 0, 1000, 2)
    ev(b, ('oracle_in', 2, 5001), [1, COLLATERAL_SHORT, 0, 0, 0, 0])
    # Payouts: n - amount == oracle_out and n <= oracle_in, exactly once and in order.
    ev(b, ('oracle_out', 2, 500, 600), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])            # n < amount
    ev(b, ('oracle_out', 2, 600, 500), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])            # 600 - 500 != 0 (a gap)
    ev(b, ('oracle_out', 2, 500, 0), [1, 8, 0, 0, 0, 0])                            # nothing
    ev(b, ('oracle_out', 2, 500, 500), [0, 0, 0, 0, 0, 500], row2=9500, total=21500, oracle_out=500)
    ev(b, ('oracle_out', 2, 500, 500), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])            # the same again: a replay
    ev(b, ('oracle_out', 1, 4500, 4000), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])          # 4,500 > the 4,000 that came in
    ev(b, ('oracle_out', 1, 4000, 3500), [0, 0, 0, 0, 0, 3500], row1=10500, total=25000, oracle_out=4000)
    ev(b, ('oracle_out', 1, 4001, 1), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])             # more out than ever came in
    # Settled at 1,000 (the bid's lots never filled: nothing moves), then in: refused.
    ev(b, ('settle', 1000), [0, 0, 0, 0, 1, 2], total=25000)
    ev(b, ('oracle_in', 1, 1), [1, MARKET_CLOSED, 0, 0, 0, 0])
    # Conservation: total + oracle_in - oracle_out is the 25,000 the accounts started with.
    assert b.total + b.oracle_in - b.oracle_out == 25000
    return cases


def check_house_revenue():
    """The house's revenue into the oracle (docs/oracle.md), every expectation computed by
    hand in the comments: only once Final, only the credit owner, exactly its revenue (its own cash above its net
    bridge funding) at n = oracle_in after it, once; a loss or a short settlement moves nothing."""
    cases = 0

    def ev(book, event, want, **state):
        nonlocal cases
        got = book.apply(event)
        assert got == want, f'house revenue: {event}: got {got}, want {want}'
        for name, value in state.items():
            have = book.total if name == 'total' else book.rows[int(name[3:])][1] if name.startswith('row') else \
                getattr(book, name)
            assert have == value, f'house revenue: {event}: {name} {have}, want {value}'
        cases += 1

    # k = 2 a tick, value = tick. The owner 0 brought 1,000 through the bridge (received 1,000) and holds a line of
    # 5,000: row 6,000. Trader 1 holds 100,000. oracle_in 300 already (users' deposits).
    b = Book(2, 1, 0, accounts=3, capacity=24)
    b.rows[0] = [0, 6000, 0, 1000]
    b.rows[1][1] = 100000
    b.total, b.credit_owner, b.credit_limit, b.oracle_in = 106000, 0, 5000, 300
    assert b.house_revenue() == 0                                   # 6,000 - 5,000 - 1,000
    ev(b, ('house_revenue', 0, 310, 10), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])   # Open: not yet
    # The owner's bid of 10 lots at 100 rests (a WORM_PLACE quote); 1 sells into it (k*q*p = 2,000): owner row 4,000.
    rest(b, 0, 0, 100, 10)
    ev(b, ('limit', 1, 1, 100, 10), [0, 0, 1, 10, 0, 1000], row0=4000)
    ev(b, ('close',), [0, 0, 0, 0, 0, 0])
    ev(b, ('house_revenue', 0, 310, 10), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])   # Closed: not yet
    # Settled at 400: s = 800 a lot; owner row 4,000 + 10 x 800 = 12,000, less the line: 7,000; revenue 7,000 - 1,000.
    ev(b, ('settle', 400), [0, 0, 0, 0, 0, 0], row0=7000, credit_limit=0)
    assert b.house_revenue() == 6000
    ev(b, ('house_revenue', 1, 6300, 6000), [1, BAD_ACCOUNT, 0, 0, 0, 0])      # not the credit owner
    ev(b, ('house_revenue', 0, 300, 0), [1, 8, 0, 0, 0, 0])                    # nothing
    ev(b, ('house_revenue', 0, 6299, 5999), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])  # less than its revenue
    ev(b, ('house_revenue', 0, 6301, 6001), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])  # more
    ev(b, ('house_revenue', 0, 6000, 6000), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])  # n not oracle_in after it
    total = b.total
    # Exactly its revenue: row 1,000 (its funding stays), the total down 6,000, oracle_in 6,300.
    ev(b, ('house_revenue', 0, 6300, 6000), [0, 0, 0, 0, 0, 6000], row0=1000, total=total - 6000, oracle_in=6300)
    ev(b, ('house_revenue', 0, 6300, 6000), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])  # the same again: nothing left
    assert b.house_revenue() == 0 and b.total + b.oracle_in - b.oracle_out == 106000 - 5000 + 300

    # Funding counted from 0: an owner that took out more than it brought (sent 3,000 > received 1,000) has its whole
    # row as revenue; a loss (row below its funding) moves nothing.
    b = Book(2, 1, 0, accounts=2, capacity=24)
    b.rows[0] = [0, 500, 3000, 1000]
    b.total, b.credit_owner, b.phase = 500, 0, 2
    assert b.house_revenue() == 500
    ev(b, ('house_revenue', 0, 500, 500), [0, 0, 0, 0, 0, 500], row0=0, oracle_in=500)
    b = Book(2, 1, 0, accounts=2, capacity=24)
    b.rows[0] = [0, 800, 0, 1000]
    b.total, b.credit_owner, b.phase = 800, 0, 2
    ev(b, ('house_revenue', 0, 1, 1), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])        # a loss of 200: no revenue
    # A short settlement (D > 0): the owner's row is 0 and nothing moves.
    b = Book(2, 1, 0, accounts=2, capacity=24)
    b.total, b.credit_owner, b.phase, b.short_d, b.short_r = 1000, 0, 2, 50, 1000
    b.rows[0] = [0, 0, 0, 0]
    b.rows[1][1] = 1000
    assert b.house_revenue() == 0
    ev(b, ('house_revenue', 0, 1, 1), [1, ORACLE_OUT_ORDER, 0, 0, 0, 0])
    # No credit owner.
    b.credit_owner = NO_CREDIT_OWNER
    ev(b, ('house_revenue', 0, 1, 1), [1, BAD_ACCOUNT, 0, 0, 0, 0])
    return cases


def check_credit():
    """The credit line's rules (docs/markets.md), every expectation computed by hand in the
    comments: the line import (raise, lower, clamped at exposure, no owner), the owner's TRADE refused 16, the owner's
    withdraw bound, settlement with and without a shortfall, the debit rule after it, and D past 32 bits."""
    import copy
    cases = 0

    def ev(book, event, want, **state):
        nonlocal cases
        got = book.apply(event)
        assert got == want, f'credit: {event}: got {got}, want {want}'
        for name, value in state.items():
            have = book.total if name == 'total' else book.rows[int(name[3:])][1] if name.startswith('row') else \
                getattr(book, name)
            assert have == value, f'credit: {event}: {name} {have}, want {value}'
        cases += 1

    # k = 2 cash units a tick, value = tick (lo 0, 1 a tick): s = 2 * value. Owner 0 holds 1,000; traders 1 and 2 hold
    # 100,000 each. total 201,000.
    b = Book(2, 1, 0, accounts=4, capacity=24)
    for a, amount in ((0, 1000), (1, 100000), (2, 100000)):
        b.rows[a][1] = amount
    b.total = 201000
    none = copy.deepcopy(b)
    ev(none, ('credit', 100), [1, BAD_ACCOUNT, 0, 0, 0, 0])                    # no credit owner: BAD_ACCOUNT
    b.credit_owner = 0
    # raise: free 1,000, L' = max(5,000, 0 - 1,000) = 5,000; row 6,000
    ev(b, ('credit', 5000), [0, 0, 0, 0, 0, 5000], row0=6000, total=206000, credit_limit=5000)
    # lower with the line unused: free 6,000, L' = max(2,000, 5,000 - 6,000) = 2,000; row 3,000
    ev(b, ('credit', 2000), [0, 0, 0, 0, 0, 2000], row0=3000, total=203000, credit_limit=2000)
    ev(b, ('credit', 4000), [0, 0, 0, 0, 0, 4000], row0=5000, total=205000, credit_limit=4000)
    ev(b, ('limit', 0, 0, 400, 1), [1, CREDIT_OWNER, 0, 0, 0, 0], row0=5000)   # its own TRADE while L > 0
    # the owner's withdraw: row 5,000 - L 4,000 - k*(lock 0 + reserve 0) = 1,000
    ev(b, ('withdraw', 0, 1001), [1, COLLATERAL_SHORT, 0, 0, 0, 0], row0=5000)
    ev(b, ('withdraw', 0, 1000), [0, 0, 0, 0, 0, 1000], row0=4000, total=204000)
    # A quote beyond its own cash (cash 0 now): bid 500 x 4 reserves 2 * 2,000 = 4,000 = the whole row (free 0).
    rest(b, 0, 0, 500, 4)
    assert b.free(0) == 0
    # trader 1 sells 4 at 500: the owner pays 4 * 500 * 2 = 4,000 out of the line (row 0, cash -4,000, net +4)
    ev(b, ('limit', 1, 1, 500, 4), [0, 0, 1, 4, 0, 2000], row0=0, row1=104000, total=204000)
    # clamped at exposure: free 0, L' = max(1,000, 4,000 - 0) = 4,000
    ev(b, ('credit', 1000), [0, 0, 0, 0, 0, 4000], row0=0, credit_limit=4000)
    # a deposit of 1,500 to its owner, then L* 1,000: L' = max(1,000, 4,000 - 1,500) = 2,500; row 0 (cash -2,500)
    ev(b, ('deposit', 0, 1500), [0, 0, 0, 0, 0, 1500], row0=1500, total=205500)
    ev(b, ('credit', 1000), [0, 0, 0, 0, 0, 2500], row0=0, total=204000, credit_limit=2500)
    ev(b, ('limit', 0, 1, 600, 1), [1, CREDIT_OWNER, 0, 0, 0, 0])
    ev(b, ('withdraw', 0, 1), [1, COLLATERAL_SHORT, 0, 0, 0, 0])            # free 0 - L 2,500 < 1
    whole = copy.deepcopy(b)

    # Settled at value 100 (s = 200): owner P = 0 + 4 * 200 = 800, real = 800 - 2,500 = -1,700: row 0, D = 1,700,
    # R = 204,000 - 800 = 203,200 (trader 1: 104,000 - 800 = 103,200; trader 2: 100,000); total 203,200.
    ev(b, ('settle', 100), [0, 0, 1700, 0, 0, 0], row0=0, row1=103200, row2=100000, total=203200, credit_limit=0,
       short_d=1700, short_r=203200)
    ev(b, ('credit', 5), [1, MARKET_CLOSED, 0, 0, 0, 0])
    ev(none, ('credit', TOTAL_MAX), [1, BAD_ACCOUNT, 0, 0, 0, 0])
    # a = 1,000: debit = ceil(1,000 * 203,200 / 201,500) = ceil(1,008.43) = 1,009, x = 9
    ev(b, ('withdraw', 2, 1000), [0, 0, 9, 0, 0, 1000], row2=98991, total=202191)
    assert b.rows[2][2] == 1000                                                  # sent += a, not the debit
    # trader 1's row 103,200: a = 102,337 needs ceil(102,337 * 203,200 / 201,500) = 103,201 > 103,200
    ev(b, ('withdraw', 1, 102337), [1, COLLATERAL_SHORT, 0, 0, 0, 0], row1=103200)
    # a = 102,336: debit ceil(103,199.38) = 103,200, x = 864
    ev(b, ('withdraw', 1, 102336), [0, 0, 864, 0, 0, 102336], row1=0, total=98991)
    ev(b, ('withdraw', 0, 1), [1, COLLATERAL_SHORT, 0, 0, 0, 0])            # the owner's row is 0

    # The same state settled at value 700 (s = 1,400): P = 5,600, real = 3,100 >= 0: row 3,100, D = 0; total
    # 204,000 - 2,500 = 201,500; withdrawals as before the credit.
    b = whole
    ev(b, ('settle', 700), [0, 0, 0, 0, 0, 0], row0=3100, row1=98400, row2=100000, total=201500, credit_limit=0,
       short_d=0, short_r=0)
    ev(b, ('withdraw', 0, 3100), [0, 0, 0, 0, 0, 3100], row0=0, total=198400)
    ev(b, ('withdraw', 2, 1000), [0, 0, 0, 0, 0, 1000], row2=99000)

    # D past 32 bits: k = 2,000, value = tick. The owner (cash 0) borrows 10^13 and buys 5,000,000 lots at 1,000
    # (2,000 * 1,000 * 5 * 10^6 = 10^13) from trader 1 (2 * 10^13, then 3 * 10^13). Settled at 0: P = 0, D = 10^13
    # = 2,328 * 2^32 + 1,316,134,912, R = 3 * 10^13. Trader 1 withdraws 2 * 10^13 (the custody): debit
    # 2 * 10^13 * 3 * 10^13 / (2 * 10^13) = 3 * 10^13, x = 10^13.
    b = Book(2000, 1, 0, accounts=2, capacity=24)
    b.rows[1][1] = b.total = 2 * 10 ** 13
    b.credit_owner = 0
    ev(b, ('credit', TOTAL_MAX - 2 * 10 ** 13 + 1), [1, COLLATERAL_SHORT, 0, 0, 0, 0], row0=0)   # total past 2^62
    ev(b, ('credit', 10 ** 13), [0, 0, 0, 0, 0, 10 ** 13], row0=10 ** 13)
    rest(b, 0, 0, 1000, 5 * 10 ** 6)
    ev(b, ('limit', 1, 1, 1000, 5 * 10 ** 6), [0, 0, 1, 5 * 10 ** 6, 0, 5 * 10 ** 9], row0=0, row1=3 * 10 ** 13)
    ev(b, ('settle', 0), [0, 0, 1316134912, 2328, 0, 0], row0=0, total=3 * 10 ** 13, short_d=10 ** 13,
       short_r=3 * 10 ** 13)
    ev(b, ('withdraw', 1, 2 * 10 ** 13), [0, 0, 1316134912, 2328, 0, 2 * 10 ** 13], row1=0, total=0)
    return cases


def check_spot():
    """SpotBook on hand-computed cases, on the design's grid: a lot of 10,000 AMBA (10^13 base units), the centre at
    2 USDC a lot (2,000,000 quote units) on tick 512, a step of 0.1% (2,000), so lo = 2,000,000 - 512 x 2,000 =
    976,000 and cost(p) = 976,000 + 2,000 p. Returns the number of events checked."""
    lot, n = 10 ** 13, 0
    b = SpotBook(976_000, 2_000, lot, accounts=16, faucet=True)
    a_, b_ = 0, 1
    b.rows[a_][:2] = [5 * lot, 10_000_000]
    b.rows[b_][:2] = [0, 3_000_000]
    b.total = [5 * lot, 13_000_000]

    def ev(e, want, **rows):
        nonlocal n
        got = b.apply(e)
        assert got == want, (e, got, want)
        for name, row in rows.items():
            assert b.rows[{'a': a_, 'b': b_}[name]] == row, (e, name, b.rows[{'a': a_, 'b': b_}[name]], row)
        n += 1
    assert b.cost(512) == 2_000_000 and b.cost(513) == 2_002_000
    ev(('limit', a_, 1, 513, 3), [0, 0, 0, 0, 3, 0])                         # 1: A asks 3 @513, 3 lots held back
    ev(('limit', a_, 1, 514, 3), [1, COLLATERAL_SHORT, 0, 0, 0, 0])          # 2: 3 more: free base is 2 lots
    ev(('limit', b_, 0, 515, 2), [1, COLLATERAL_SHORT, 0, 0, 0, 0])          # 3: 2 x cost(515) = 4,012,000 > 3,000,000
    ev(('limit', b_, 0, 515, 1), [0, 0, 1, 1, 0, 513],                       # 4: 2,006,000 admitted, fills @513
       a=[4 * lot, 12_002_000, 0, 0, 0, 0], b=[lot, 998_000, 0, 0, 0, 0])
    ev(('withdraw', a_, ASSET_BASE, 3 * lot), [1, COLLATERAL_SHORT, 0, 0, 0, 0])  # 5: 2 lots of A's 4 are held back
    ev(('withdraw', a_, ASSET_BASE, 2 * lot), [0, 0, 0, 0, 0, 2 * lot], a=[2 * lot, 12_002_000, 0, 2 * lot, 0, 0])
    ev(('deposit', b_, ASSET_QUOTE, 5_000_000), [0, 0, 0, 0, 0, 5_000_000], b=[lot, 5_998_000, 0, 0, 5_000_000, 0])
    ev(('deposit', b_, ASSET_QUOTE, 5_000_000), [0, 0, 0, 0, 0, 0], b=[lot, 5_998_000, 0, 0, 5_000_000, 0])  # 8: resent
    ev(('limit', b_, 0, 512, 2), [0, 0, 0, 0, 2, 0])                         # 9: rests, 4,000,000 held back
    ev(('withdraw', b_, ASSET_QUOTE, 1_998_001), [1, COLLATERAL_SHORT, 0, 0, 0, 0])
    ev(('limit', a_, 1, 510, 4), [1, COLLATERAL_SHORT, 0, 0, 0, 0])          # 11: A's free base is 0
    ev(('cancel', a_, 1, 513, 1), [0, 0, 0, 0, 2, 0])                        # 12: the ask of event 1 (2 left)
    ev(('limit', a_, 1, 510, 2), [0, 0, 1, 2, 0, 1024],                      # 13: fills B's bid @512, the maker's
       a=[0, 16_002_000, 0, 2 * lot, 0, 0], b=[3 * lot, 1_998_000, 0, 0, 5_000_000, 0])
    assert b.total == [3 * lot, 18_000_000] and b.orders == 0
    assert b.fills == [(9, b_, 512, 2)]
    # A self fill moves nothing and consumes the order; a deposit without the faucet, the bridge's, a stale total.
    ev(('limit', b_, 1, 500, 1), [0, 0, 0, 0, 1, 0])
    ev(('limit', b_, 0, 500, 1), [0, 0, 1, 1, 0, 500], b=[3 * lot, 1_998_000, 0, 0, 5_000_000, 0])  # cost(500) 1,976,000
    b.faucet = False
    ev(('deposit', b_, ASSET_BASE, lot), [1, UNKNOWN_OP, 0, 0, 0, 0])
    ev(('bridge_in', b_, ASSET_QUOTE, 6_000_000), [0, 0, 0, 0, 0, 1_000_000], b=[3 * lot, 2_998_000, 0, 0, 6_000_000, 0])
    ev(('bridge_in', b_, ASSET_QUOTE, 4_000_000), [0, 0, 0, 0, 0, 0])
    ev(('withdraw', b_, ASSET_QUOTE, 0), [1, BAD_QTY, 0, 0, 0, 0])
    # The form: a cash op's asset past 1, a price on a cash op, a limit's side, a price off the grid.
    assert b.apply_row((0, OP_WITHDRAW, 2, 0, 0, b_, 0, 0, 0, 0, 0, 1, 0, 0)) == [1, BAD_SIDE, 0, 0, 0, 0]
    assert b.apply_row((0, OP_WITHDRAW, 1, 0, 0, b_, 5, 0, 0, 0, 0, 1, 0, 0)) == [1, BAD_FORMAT, 0, 0, 0, 0]
    assert b.apply_row((0, OP_LIMIT, 1, 0, 0, b_, TICKS, 1, 0, 0, 0, 0, 0, 0)) == [1, BAD_PRICE, 0, 0, 0, 0]
    n += 3
    # The book full: the order is accepted and nothing rests (a remainder with fills always finds the slots its fills
    # emptied); self fills then free them.
    c = SpotBook(10, 1, 1, accounts=16, capacity=2)
    c.rows[0][:2] = [10, 10_000]
    c.total = [10, 10_000]
    assert c.apply(('limit', 0, 1, 100, 1)) == [0, 0, 0, 0, 1, 0] and c.apply(('limit', 0, 1, 101, 1))[4] == 1
    assert c.apply(('limit', 0, 1, 102, 1)) == [0, CAPACITY, 0, 0, 0, 0]
    assert c.apply(('limit', 0, 0, 102, 3)) == [0, 0, 2, 2, 1, 201]   # 3 x cost(102) = 336 held back first
    assert c.rows[0][:2] == [10, 10_000] and c.orders == 1 and c.free(0, ASSET_QUOTE) == 10_000 - 112
    return n + 4


# ---- the unified engine's checks --------------------------------------------------------------------------------------
VECTOR_REQUESTS = dict(limit=OP_LIMIT, cancel=OP_CANCEL, deposit=OP_DEPOSIT, withdraw=OP_WITHDRAW,
                       bridge_in=OP_BRIDGE_IN, oracle_in=OP_ORACLE_IN, move=OP_MOVE)
VECTOR_IMPORTS = dict(close=IMP_CLOSE, settle=IMP_SETTLE, oracle_price=IMP_ORACLE_PRICE, credit=IMP_CREDIT,
                      oracle_out=IMP_ORACLE_OUT, house_revenue=IMP_HOUSE_REVENUE, list=IMP_LIST, retire=IMP_RETIRE,
                      roll=IMP_ROLL, house_line=IMP_HOUSE_LINE, house_target=IMP_HOUSE_TARGET)
VECTOR_FIELDS = dict(v=0, op=1, side=2, f=3, m=4, a=5, p=6, q=7, pad=8, nonce=9, t=10, r0=11, r1=12, r2=13)


def vector_int(text):
    """A vector file's number: decimal, 0x hex, `none` (CREDIT_NONE), 2^N, 2^N+K or 2^N-K; `_` separators."""
    import re
    text = text.replace('_', '')
    if text == 'none':
        return CREDIT_NONE
    if text in ('live', 'retired'):
        return DIR_LIVE if text == 'live' else DIR_RETIRED
    power = re.fullmatch(r'2\^(\d+)(?:([+-])(\d+))?', text)
    if power:
        value = 1 << int(power.group(1))
        if power.group(2):
            value += int(power.group(3)) * (1 if power.group(2) == '+' else -1)
        return value
    return int(text, 16) if text.lower().startswith('0x') else int(text)


def vector_pairs(words):
    out = {}
    for word in words:
        key, _, value = word.partition('=')
        if not _:
            raise ValueError(f'not KEY=VALUE: {word}')
        out[key] = value
    return out


def unified_vectors(path):
    """The vector file's cases: [(name, options, [(line number, words), ...])]."""
    cases = []
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        words = raw.split('#', 1)[0].split()
        if not words:
            continue
        if words[0] == 'case':
            cases.append((words[1], {k: vector_int(v) for k, v in vector_pairs(words[2:]).items()}, []))
        else:
            cases[-1][2].append((number, words))
    return cases


def section_word(sec, key):
    """A `section` line's key, read from a UnifiedSection."""
    named = dict(kind=sec.kind, executed=sec.executed, live=sec.count, phase=sec.phase, product=sec.product,
                 expiry=sec.expiry, roll_lots=sec.roll[0], roll_ticks=sec.roll[1], rolls=sec.rolls, owner=sec.owner,
                 credit_limit=sec.credit_limit, short_d=sec.short_d, short_r=sec.short_r, oracle_in=sec.oracle_in,
                 oracle_out=sec.oracle_out, n=sec.record[0], value=sec.record[1], rk=sec.record[2], s=sec.record[3],
                 source=sec.record[4], target=sec.target, ref=sec.ref, ref_n=sec.ref_n, ref_t=sec.ref_t,
                 frozen=sec.frozen)
    if key in named:
        return named[key]
    words = ('lo_value', 'vpt', 'k') if sec.kind == FUTURES else ('lo', 'step', 'lot')
    if key in words:
        return sec.words[words.index(key)]
    if key.startswith('net.'):
        return sec.net.get(int(key[4:]), 0)
    if key.startswith('agg.'):
        return sec.sums(int(key[4:]))
    raise ValueError(f'no section key {key}')


def run_unified_case(name, options, lines, book_class=None):
    """One case of the vector file through UnifiedBook (or `book_class`, the same interface). Returns (events, checks)."""
    b = (book_class or UnifiedBook)(accounts=options.get('accounts', 8), orders=options.get('orders', 24),
                                    sections=options.get('sections', UNIFIED_SECTIONS),
                                    directory=options.get('directory', UNIFIED_DIRECTORY),
                                    faucet=bool(options.get('faucet', 1)),
                                    **(dict(spot_house=True) if options.get('house') else {}))
    events = checks = 0
    for number, w in lines:
        where = f'unified-u1 {name} (line {number})'
        kind = w[0]
        if kind == 'genesis':
            b.genesis(vector_int(w[1]), vector_int(w[2]), vector_int(w[3]) if len(w) > 3 else 0)
            continue
        if kind in ('req', 'imp', 'place'):
            bar = w.index('=>')
            tx = [0] * 14
            fields = w[1:bar] if kind == 'place' else w[2:bar]
            if kind == 'place':
                tx[1] = OP_LIMIT
            elif '=' not in w[1]:
                tx[1] = (VECTOR_REQUESTS if kind == 'req' else VECTOR_IMPORTS)[w[1]]
            else:
                fields = w[1:bar]
            for key, value in vector_pairs(fields).items():
                tx[VECTOR_FIELDS[key]] = vector_int(value)
            entry = dict(req=ENTRY_REQUEST, imp=ENTRY_IMPORT, place=ENTRY_PLACE)[kind]
            got = b.apply(entry, tuple(tx))
            want = [vector_int(x) for x in w[bar + 1:]]
            assert got == want, f'{where}: {" ".join(w[:bar])}: got {got}, want {want}'
            events += 1
            continue
        checks += 1
        if kind == 'fills':
            want = [tuple(vector_int(x) for x in item.split(':')) for item in w[1:]]
            assert b.fills == want, f'{where}: fills {b.fills}, want {want}'
        elif kind == 'row':
            a = vector_int(w[1])
            row = b.rows[a]
            have = dict(usdc=row[0], amba=row[1], usdc_received=row[2], usdc_sent=row[3], amba_received=row[4],
                        amba_sent=row[5], req_usdc=b.req_usdc(a), req_amba=b.req_amba(a), free_usdc=b.free_usdc(a),
                        free_amba=b.free_amba(a))
            for key, value in vector_pairs(w[2:]).items():
                assert have[key] == vector_int(value), f'{where}: row {a} {key} {have[key]}, want {value}'
        elif kind == 'section':
            sec = b.section(vector_int(w[1]))
            assert sec is not None, f'{where}: section {w[1]} is not live'
            for key, value in vector_pairs(w[2:]).items():
                want = [vector_int(x) for x in value.split(',')] if key.startswith('agg.') else vector_int(value)
                have = section_word(sec, key)
                assert have == want, f'{where}: section {w[1]} {key} {have}, want {value}'
        elif kind == 'book':
            sec = b.section(vector_int(w[1]))
            assert sec is not None, f'{where}: section {w[1]} is not live'
            want = [tuple(vector_int(x) for x in item.split(':')) for item in w[2:]]
            assert sec.book() == want, f'{where}: book {sec.book()}, want {want}'
        elif kind == 'dir':
            market = vector_int(w[1])
            entry = next((e for e in b.directory if e[0] == market), None)
            assert entry is not None, f'{where}: {market} is not in the directory'
            for key, value in vector_pairs(w[2:]).items():
                have = dict(kind=entry[1], state=entry[2], slot=entry[3])[key]
                assert have == vector_int(value), f'{where}: dir {market} {key} {have}, want {value}'
        elif kind == 'engine':
            have = dict(executed=b.executed, total_usdc=b.total[0], total_amba=b.total[1],
                        sections=len(b.live_sections()), directory=len(b.directory))
            for key, value in vector_pairs(w[1:]).items():
                assert have[key] == vector_int(value), f'{where}: engine {key} {have[key]}, want {value}'
        else:
            raise ValueError(f'{where}: unknown line {w[0]}')
    bad = b.invariants()
    assert not bad, f'unified-u1 {name}: invariants: {bad}'
    return events, checks


def check_unified(path=None):
    """The hand vectors of tensor/model/vectors/unified-u1.txt (also read by tensor/model/tests/unified.rs) through
    UnifiedBook: every outcome, fill and checked word, and the invariants at each case's end."""
    path = path or Path(__file__).resolve().parents[4] / 'model/vectors/unified-u1.txt'
    cases = events = checks = 0
    for name, options, lines in unified_vectors(path):
        e, c = run_unified_case(name, options, lines)
        cases += 1
        events += e
        checks += c
    return dict(cases=cases, events=events, checks=checks)

# ---- single-section equivalence: Book's and SpotBook's checks replayed through UnifiedBook --------------------------
TWIN_MARKET = 1
TWIN = dict(events=0, places=0, loads=0, skipped={})


def twin_skip(why):
    TWIN['skipped'][why] = TWIN['skipped'].get(why, 0) + 1


class TwinBook(Book):
    """Book, with a UnifiedBook of one futures section (id TWIN_MARKET) beside it. Every event Book applies is applied
    to the unified engine too and must give the same outcome, fills, position and state (rows, positions, frees, book,
    phase, line, oracle counters). A check that writes Book's fields directly (a genesis, an owner, a phase) is seen
    before the next event and the unified engine is loaded from Book's state again (counted in TWIN['loads'])."""

    unified = None

    def load(self):
        u = UnifiedBook(accounts=len(self.rows), orders=self.capacity, faucet=True)
        sec = UnifiedSection(TWIN_MARKET, FUTURES, 0, 0, (self.lo, self.vpt, self.k), self.credit_owner)
        u.slots[0] = sec
        u.directory.append([TWIN_MARKET, FUTURES, DIR_LIVE, 0])
        for a, (net, coll, sent, received) in enumerate(self.rows):
            u.rows[a] = [coll, 0, received, sent, 0, 0]
            if net:
                sec.net[a] = net
        u.total = [self.total, 0]
        for side in (0, 1):
            for price in self.prices[side]:
                for position, acct, rem in self.levels[(side, price)]:
                    sec.executed = position
                    sec.rest(acct, side, price, rem)
        sec.executed = u.executed = self.pos
        sec.phase, sec.record[3] = self.phase, self.s
        sec.credit_limit, sec.short_d, sec.short_r = self.credit_limit, self.short_d, self.short_r
        sec.oracle_in, sec.oracle_out = self.oracle_in, self.oracle_out
        self.unified = u
        TWIN['loads'] += 1

    def differs(self):
        """Where the unified engine's state differs from Book's, or None."""
        u = self.unified
        sec = u.section(TWIN_MARKET)
        if u.total != [self.total, 0]:
            return f'totals {u.total} vs {self.total}'
        for a, (net, coll, sent, received) in enumerate(self.rows):
            if u.rows[a] != [coll, 0, received, sent, 0, 0] or sec.net.get(a, 0) != net:
                return f'account {a}: {u.rows[a]} net {sec.net.get(a, 0)} vs Book {self.rows[a]}'
            if sec.sums(a) != self.agg[a] or u.free_usdc(a) != self.free(a):
                return f'account {a}: sums {sec.sums(a)} free {u.free_usdc(a)} vs Book {self.agg[a]} {self.free(a)}'
        book = [(side, price, *o) for side in (0, 1) for price in self.prices[side] for o in self.levels[(side, price)]]
        if sec.book() != book:
            return 'the book'
        if (sec.executed, sec.phase, sec.record[3], sec.owner, sec.credit_limit, sec.short_d, sec.short_r,
                sec.oracle_in, sec.oracle_out) != (self.pos, self.phase, self.s, self.credit_owner, self.credit_limit,
                                                   self.short_d, self.short_r, self.oracle_in, self.oracle_out):
            return 'the section header'
        return None

    def translate(self, ev):
        """(entry, TxVector) of a Book event, or (None, why) for one contract section 9 (or 8, O1) makes differ."""
        op, args = ev[0], [int(x) for x in ev[1:]]
        tx = [0] * 14
        tx[4] = TWIN_MARKET
        if op in ('limit', 'cancel'):
            tx[1] = OP_LIMIT if op == 'limit' else OP_CANCEL
            tx[5], tx[2], tx[6] = args[:3]
            tx[7 if op == 'limit' else 10] = args[3]
            return ENTRY_REQUEST, tx
        if op == 'deposit':
            if self.phase:
                return None, 'a deposit naming a closed market credits (contract 9)'
            tx[1], tx[5], tx[11] = OP_BRIDGE_IN, args[0], args[1]
            return ENTRY_REQUEST, tx
        if op == 'withdraw':
            if self.phase == 2 and self.short_d:
                return None, 'a withdraw after a short settlement is not haircut (contract 8, O1)'
            tx[1], tx[5], tx[11] = OP_WITHDRAW, args[0], args[1]
            return ENTRY_REQUEST, tx
        if op == 'oracle_in':
            tx[1], tx[5], tx[11] = OP_ORACLE_IN, args[0], args[1]
            return ENTRY_REQUEST, tx
        if op in ('close', 'settle', 'credit'):
            tx[1] = dict(close=IMP_CLOSE, settle=IMP_SETTLE, credit=IMP_CREDIT)[op]
            if args:
                tx[11] = args[0]
            return ENTRY_IMPORT, tx
        if op in ('oracle_out', 'house_revenue'):
            tx[1] = IMP_ORACLE_OUT if op == 'oracle_out' else IMP_HOUSE_REVENUE
            tx[5], tx[10], tx[11] = args
            return ENTRY_IMPORT, tx
        return None, f'{op}: kind-13 shared USDC is not in the unified engine (design 2.5)'

    def apply(self, ev):
        if self.unified is None or self.differs():
            self.load()
        entry, tx = self.translate(ev)
        want = super().apply(ev)
        if entry is None:
            twin_skip(tx)
            self.unified = None
            return want
        got = self.unified.apply(entry, tuple(tx))
        assert got == [self.pos] + want, f'twin: {ev}: unified {got}, Book {[self.pos] + want}'
        assert self.unified.fills == self.fills, f'twin: {ev}: fills {self.unified.fills} vs {self.fills}'
        diff = self.differs()
        assert diff is None, f'twin: {ev}: {diff}'
        TWIN['events'] += 1
        return want


def twin_rest(book, acct, side, price, qty):
    """oracle.rest (a WORM_PLACE quote) on Book and, for a twin, the harness's PLACE on the unified engine."""
    twin = isinstance(book, TwinBook)
    if twin and (book.unified is None or book.differs()):
        book.load()
    ORIGINAL['rest'](book, acct, side, price, qty)
    if twin:
        got = book.unified.apply(ENTRY_PLACE, (0, OP_LIMIT, side, 0, TWIN_MARKET, acct, price, qty, 0, 0, 0, 0, 0, 0))
        assert got == [book.pos, 0, 0, 0, 0, qty, 0], f'twin: PLACE {acct} {side} {price} {qty}: {got}'
        diff = book.differs()
        assert diff is None, f'twin: PLACE: {diff}'
        TWIN['places'] += 1


class TwinSpotBook(SpotBook):
    """SpotBook with a UnifiedBook of one spot section beside it (usdc = quote, amba = base), as TwinBook."""

    unified = None

    def uid(self):
        return self.market or TWIN_MARKET          # a section id is never 0

    def load(self):
        u = UnifiedBook(accounts=len(self.rows), orders=self.capacity, faucet=self.faucet)
        sec = UnifiedSection(self.uid(), SPOT, 0, 0, (self.lo, self.step, self.lot), CREDIT_NONE)
        u.slots[0] = sec
        u.directory.append([self.uid(), SPOT, DIR_LIVE, 0])
        for a, (base, quote, base_received, base_sent, quote_received, quote_sent) in enumerate(self.rows):
            u.rows[a] = [quote, base, quote_received, quote_sent, base_received, base_sent]
        u.total = [self.total[1], self.total[0]]
        for side in (0, 1):
            for price in self.prices[side]:
                for position, acct, rem in self.levels[(side, price)]:
                    sec.executed = position
                    sec.rest(acct, side, price, rem)
        sec.executed = u.executed = self.pos
        sec.roll = list(self.roll)
        self.unified = u
        TWIN['loads'] += 1

    def differs(self):
        u = self.unified
        sec = u.section(self.uid())
        if u.total != [self.total[1], self.total[0]] or u.faucet != self.faucet:
            return 'totals or faucet'
        for a, (base, quote, base_received, base_sent, quote_received, quote_sent) in enumerate(self.rows):
            if u.rows[a] != [quote, base, quote_received, quote_sent, base_received, base_sent]:
                return f'account {a}: {u.rows[a]} vs SpotBook {self.rows[a]}'
            if u.free_usdc(a) != self.free(a, ASSET_QUOTE) or u.free_amba(a) != self.free(a, ASSET_BASE) or \
                    sec.sums(a) != self.sums(a):
                return f'account {a}: frees'
        book = [(side, price, *o) for side in (0, 1) for price in self.prices[side] for o in self.levels[(side, price)]]
        if sec.book() != book or sec.executed != self.pos or sec.roll != list(self.roll) or \
                sec.words != (self.lo, self.step, self.lot):
            return 'the section'
        return None

    def apply_row(self, row):
        if self.unified is None or self.differs():
            self.load()
        op, r0 = row[1], row[11]
        want = super().apply_row(row)
        why = None
        if op == OP_MOVE:
            why = 'MOVE is new (contract 3.3)'
        if why:
            twin_skip(why)
            self.unified = None
            return want
        tx = list(row)
        tx[4] = self.uid() if row[4] == self.market else 0
        got = self.unified.apply(ENTRY_REQUEST, tuple(tx))
        assert got == [self.pos] + want, f'twin spot: {row}: unified {got}, SpotBook {[self.pos] + want}'
        assert self.unified.fills == self.fills, f'twin spot: {row}: fills'
        diff = self.differs()
        assert diff is None, f'twin spot: {row}: {diff}'
        TWIN['events'] += 1
        return want


ORIGINAL = {}


def check_unified_equivalence():
    """Contract's equivalence target: Book's checks (the collateral vectors, check_oracle_cash, check_house_revenue,
    check_credit) and SpotBook's (check_spot) replayed through UnifiedBook with one section, event for event, by
    running them with Book, SpotBook and rest standing for the twins above. Skipped (contract 9 and 8's deliberate
    differences): a deposit naming a closed market, a withdraw after a short settlement (no haircut), kind-13 transfers;
    for spot, MOVE. Returns the counts."""
    module = globals()
    ORIGINAL.update(Book=module['Book'], SpotBook=module['SpotBook'], rest=module['rest'])
    TWIN.update(events=0, places=0, loads=0, skipped={})
    module.update(Book=TwinBook, SpotBook=TwinSpotBook, rest=twin_rest)
    try:
        check_vectors(Path(__file__).resolve().parents[4] / 'model/vectors/collateral-v1.txt')
        check_oracle_cash()
        check_house_revenue()
        check_credit()
        check_spot()
    finally:
        module.update(ORIGINAL)
    return dict(events=TWIN['events'], places=TWIN['places'], loads=TWIN['loads'], skipped=dict(TWIN['skipped']))

def check_differential(seed, events, accounts=6, capacity=24):
    """Event for event against collateral_vectors.Market on random books built to hit every rule:
    self fills, refusals near the bound, capacity drops, missing and foreign cancels, deposits."""
    import random
    from collateral_vectors import Market
    rng = random.Random(seed)
    k, vpt, lo = 3, 7, 0
    a, b = Market(k, vpt, lo, accounts, capacity), Book(k, vpt, lo, accounts, capacity)
    for acct in range(accounts):
        amount = rng.choice((0, 50, 3000, 30000, 10 ** 7))
        a.rows[acct][1] = b.rows[acct][1] = amount
        a.total += amount
        b.total += amount
    placed = []
    for _ in range(events):
        acct = rng.randrange(accounts)
        r = rng.random()
        if r < 0.55:
            ev = ('limit', acct, rng.randrange(2), rng.randrange(490, 534), rng.choice((1, 1, 2, 3, 5, 9, 40)))
        elif r < 0.85 and placed:
            pos, side, price, owner = rng.choice(placed)
            ev = ('cancel', owner if rng.random() < 0.8 else acct, side, price if rng.random() < 0.9 else price + 1, pos)
        elif r < 0.9:
            ev = ('deposit', acct, rng.randrange(0, 5000))
        elif r < 0.95:
            ev = ('withdraw', acct, rng.choice((1, 10, 100, 1000)))
        else:
            ev = ('limit', acct, rng.randrange(2), rng.randrange(1024), rng.randrange(0, 4))
        got, want = b.apply(ev), a.apply(ev)
        assert got == want and b.fills == a.fills, (ev, got, want, b.fills, a.fills)
        assert b.rows == a.rows and b.total == a.total and b.pos == a.pos, ev
        book = {key: [list(o) for o in q] for key, q in b.levels.items()}
        assert book == {key: q for key, q in a.book.items() if q}, ev
        for acct2 in range(accounts):
            assert b.agg[acct2] == a.aggregates(acct2), ev
        if ev[0] == 'limit' and got[4]:
            placed.append((b.pos, ev[2], ev[3], ev[1]))
    return events


def check_recorded(data):
    """The recorded fixture's first two ranges: the pinned probe's known roots, and the same
    state as the bundle's Oracle."""
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rolling_stress_abort import KNOWN_ROOTS
    from core_b_funded_body import requests_from_kept_body
    from core_b_funded_oracle import Oracle
    corpus = data / 'funded-corpus-512x8192'
    m = json.loads((corpus / 'manifest.json').read_text())
    mine, theirs = Replay(m['terms'], m['collateral']), Oracle(m['terms'], m['collateral'], fixture_arrivals=False)
    out = []
    for i, row in enumerate([m['bootstrap'], m['ranges'][0]]):
        requests = requests_from_kept_body((corpus / row['file']).read_bytes())
        roots = mine.range(requests)
        for j, r in enumerate(requests):
            theirs.apply(r, row['begin'] + j)
        out.append(roots['receipt_root'] == KNOWN_ROOTS[i]['receipt_root'] and roots['rolling_root'] == KNOWN_ROOTS[i]['rolling_root'])
    out.append(mine.state_words() == theirs.state_words())
    return all(out)


if __name__ == '__main__':
    import argparse
    import json
    import time
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('check',))
    ap.add_argument('--data', type=Path, default=Path('/opt/ameba-dev/cache/tensor-order-pipeline/term-api'))
    ap.add_argument('--events', type=int, default=40000)
    args = ap.parse_args()
    tensor = Path(__file__).resolve().parents[4]
    started = time.monotonic()
    cases, events = check_vectors(tensor / 'model/vectors/collateral-v1.txt')
    differential = sum(check_differential(seed, args.events // 4) for seed in range(4))
    result = dict(vectors_cases=cases, vectors_events=events, differential_events=differential,
                  credit_events=check_credit(),
                  oracle_cash_events=check_oracle_cash(),
                  house_revenue_events=check_house_revenue(),
                  spot_events=check_spot(),
                  unified=check_unified(),
                  unified_single_section=check_unified_equivalence(),
                  recorded_roots_and_state=check_recorded(args.data) if args.data.exists() else None,
                  seconds=round(time.monotonic() - started, 1))
    print(json.dumps(result))
