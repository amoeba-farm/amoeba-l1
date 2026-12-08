"""Independent FIFO/collateral replay of the signed Core B execution fixture.

Authentication refusals are specified by the fixture's inserted events. This
module checks the financial and receipt effects of that exact ordered stream.
"""
from collections import Counter
import struct

from collateral_vectors import Market
from commitment_v2_model import ACCOUNTS, ORDERS, domain, market_accounts, market_orders, sha, tree_hash
from format_b_model import control_leaf, event_leaf, fill_bytes, outcome_head, receipt_leaf


AUTH_HEADER_BYTES = 104
REQUEST_DOMAIN = domain('amoeba/tensor/request/v1')
GRANT, TRADE, CASH = 1, 3, 9
BOOK_WORDS = 4 * (1 + ACCOUNTS + ORDERS)  # the 1,024-account image's book readback


class Oracle:
    def __init__(self, terms, genesis_collateral, *, fixture_arrivals=True):
        lo, value_per_tick, k = terms
        accounts = market_accounts(len(genesis_collateral))
        self.market = Market(k, value_per_tick, lo, accounts, market_orders(len(genesis_collateral)))
        for account, amount in enumerate(genesis_collateral):
            self.market.rows[account][1] = amount
        self.market.total = sum(genesis_collateral)
        self.outcomes = Counter()
        self.fills = 0
        self.fixture_arrivals = fixture_arrivals
        self.last_outcome = None

    def apply(self, request, index):
        kind = struct.unpack_from('<I', request, 64)[0]
        body_size = struct.unpack_from('<I', request, 96)[0]
        signed = request[:AUTH_HEADER_BYTES + body_size]
        request_hash = sha(REQUEST_DOMAIN + signed)
        if kind == GRANT:
            self.market.pos += 1
            self.last_outcome = (kind, 0, 0, 0, 0, 0, 0, 0)
            leaf = control_leaf(request_hash, self.market.pos, kind, 0)
        else:
            body = signed[AUTH_HEADER_BYTES:]
            _, op, side, _, _, account, price, qty, _, _, target, amount = struct.unpack_from('<4B5I3Q', body)
            if kind == TRADE and op == 1:
                event = ('limit', account, side, price, qty)
            elif kind == TRADE and op == 2:
                event = ('cancel', account, side, price, target)
            elif kind == CASH and op in (8, 9):
                event = ('deposit' if op == 8 else 'withdraw', account, amount)
            else:
                raise ValueError(f'unexpected fixture request kind={kind} op={op}')
            outcome = self.market.apply(event)
            self.last_outcome = (kind, 0, *outcome)
            self.outcomes[(event[0], outcome[0], outcome[1])] += 1
            self.fills += len(self.market.fills)
            head = outcome_head(self.market.pos, *outcome)
            leaf = event_leaf(request_hash, [fill_bytes(*f) for f in self.market.fills], head)
        if self.fixture_arrivals:
            return receipt_leaf(leaf, 1_000_000 + index, 3 * index + 1)
        return receipt_leaf(leaf, 0, 0)

    def node_root(self, requests, indices, refused, first):
        leaves = [self.apply(requests[i], first + j)
                  for j, (i, rejected) in enumerate(zip(indices, refused, strict=True)) if not rejected]
        return tree_hash(leaves).hex()

    def state_words(self):
        m = self.market
        words = [m.pos, m.total, m.live(), 1]
        words.extend(n & ((1 << 64) - 1) for row in m.rows for n in row)
        for (side, price), level in sorted(m.book.items()):
            for position, account, remaining in level:
                words.extend((side * 1024 + price, position, account, remaining))
        return words


def requests_from_fixture(data, request_size):
    """tc_cbx_decode exports auth::Request, whose u32 length is its last word."""
    if request_size < AUTH_HEADER_BYTES + 4 or len(data) % request_size:
        raise ValueError('invalid fixture request layout')
    result = []
    for at in range(0, len(data), request_size):
        length = struct.unpack_from('<I', data, at + request_size - 4)[0]
        if not AUTH_HEADER_BYTES <= length <= request_size - 4:
            raise ValueError('invalid fixture request length')
        result.append(data[at:at + length])
    return result
