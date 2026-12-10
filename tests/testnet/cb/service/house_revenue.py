"""The house maker's revenue into its market's oracle board, on the service gateway
(docs/oracle.md).

Heads v2 (docs/oracle.md, as on Solana): per board and period, the market maker's revenue on that market
goes to the board; the prize cut to the fetchers' prize pool, the rest to the delegators of live sources. On Solana it
was funded by hand (`futures-ops heads fund`). Here the chain moves it itself:

- the revenue is the credit owner's (the house worm's account) own cash on the market once its contract settled,
  above its net funding through the bridge (settle/chain.cuh house_revenue; traffic/oracle.py Book.house_revenue);
- an import OP_HOUSE_REVENUE (kind 7, no ring row, no signature) moves exactly that amount from the house's row into the
  oracle (oracle_in); the card refuses any other amount, any other account, a market not Final, and n other than
  oracle_in after it, so whoever sends it can only make the protocol's own move, once;
- the gateway's feed carries the applied import to the oracle services (oracle_gateway.ChainOracle.committed); the
  leader's service submits the house's HouseRevenue of that amount for the market's board, which every service checks
  against the same import (tensor/model/src/user.rs CallNotes::backs) and which funds the board as a Fund does.

The house signs nothing: on production its account is slot 0, whose keys nobody holds (genesis.py), and its quotes are
sealed by validator 1's card. This module is only the sender: once the replay shows the market Final with revenue, it
sends the import (the same bytes until they commit) and logs `house-revenue` with the outcome.
"""
import struct
import threading
import time

import oracle_gateway as OG

AUTH_DOMAIN = b'amoeba/tensor/auth/v1'.ljust(32, b'\0')
VERSION = 0
RETRY_S = 30.0    # after a refusal (a bundle without the op: MALFORMED, no position): how long before the next try


def due(book):
    """The amount the chain would move now: the house's revenue once the market is Final (phase 2), else 0."""
    return book.house_revenue() if book.phase == 2 else 0


def import_request(chain, market_id, owner, n, amount):
    """The OP_HOUSE_REVENUE import (settle/chain.cuh parse_import's form): header with kind 7, the market, no account,
    nonce or session; body: version 0, op 9, side 0, the market, the credit owner, target n, reserved[0] = amount; a
    zero signature length."""
    body = struct.pack('<4B5I5Q', VERSION, OG.OP_HOUSE_REVENUE, 0, 0, market_id, owner, 0, 0, 0, 0, n, amount, 0, 0)
    header = AUTH_DOMAIN + bytes(chain) + struct.pack('<IIIIQQII', OG.IMPORT_KIND, market_id, 0, 0, 0, 0, len(body), 0)
    return header + body + b'\0\0'


class Sweeper:
    """One market's sender (service.py starts one for each market with --oracle-cash and --credit)."""

    def __init__(self, chain):
        self.c = chain
        self.counters = dict(sent=0, applied=0, refused=0)
        self.wait_until = 0.0

    def step(self):
        c = self.c
        if time.monotonic() < self.wait_until:
            return
        with c.hub.lock:
            term = c.term
            if term is None or not term.open or c.oracle is None:
                return
            book = term.market.book
            amount = due(book)
            if not amount:
                return
            request = import_request(term.chain, c.market_id, book.credit_owner, book.oracle_in + amount, amount)
        self.counters['sent'] += 1
        pend = c._submit(None, request, 'house-revenue')
        reply = pend.reply
        if reply is None or not pend.done.is_set():
            return                                      # no reply yet: the same bytes again next time (deduplicated)
        outcome = reply.get('outcome') or {}
        if reply.get('admission') == 0 and outcome.get('status') == 0:
            self.counters['applied'] += 1
            c.log('house-revenue', amount=amount, position=reply.get('position'), owner=book.credit_owner)
        else:
            self.counters['refused'] += 1
            self.wait_until = time.monotonic() + RETRY_S
            c.log('house-revenue-refused', amount=amount, admission=reply.get('admission'),
                  reason=outcome.get('reason'))

    def run(self):
        while not self.c.hub.stop.is_set():
            try:
                self.step()
            except Exception as error:  # noqa: BLE001 - logged, never fatal to the gateway
                self.c.log('house-revenue-error', error=repr(error)[:300])
                self.wait_until = time.monotonic() + RETRY_S
            time.sleep(0.5)

    def start(self):
        threading.Thread(target=self.run, daemon=True, name=f'house-revenue-{self.c.symbol}').start()
