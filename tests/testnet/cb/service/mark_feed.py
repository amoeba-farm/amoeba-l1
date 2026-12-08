"""The oracle mark on the service gateway: the worm guard's reference while the book is not two-sided.

With no two-sided outside book the house worm quotes around the ORACLE INDEX, as the Solana
maker quoted around the index. The card side (crates/tensor-gpu/worm/worm.cuh Mark and reference, settle/chain_auth.cuh
apply_import): an OP_ORACLE_PRICE import (kind 7, op 5: n = this feed's position, strictly increasing; value at body
offset 40 = the index in the market's value units; source 0) sets the market's mark to the value's tick
(settle::oracle_tick; production's grid: tick = value) when its n is above the mark's (else MARK_NOT_NEWER, 17); the
guard's R is the mark when it was applied at most the slot's max_age positions ago, a two-sided outside book moving it
at most one tick (security finding 1, 8 December 2026), else absent (every quote omitted: the book stays empty). The worm runtime puts the
mark in place of the model's anchor (tensor/worm/worm.cu k_features), so house worm #0 quotes its ladder around it.
TC_WORM_GUARD builds only (a build without the guard does not parse op 5: the leader never places it).

This module is the transport, as credit_gateway.py is the credit pool's: per market chain, the index value comes from
`DIR/m{market}/index.json` ({"value": V}, written by whatever reads the index: the index feed's job) or, TEST, from
--mark-test SYMBOL=VALUE; each new tick becomes a new ring row (n + 1) in every validator's ring file
`DIR/m{market}/ring-{v}.bin`, which that validator's driver posts into its card's import ring (TC_TERM_MARK_RING,
'{role}' its role, beside the oracle's and the credit pool's; pinned/bundle/driver/oracle_ring.py) and acknowledges in
`PATH.posted`; once every present validator posted the row, the import is submitted (as the oracle's and the credit
pool's imports are). A row is posted only when the tick changes, and once more at each term (the worm table, and so
the mark, starts empty every term), so the mark's rows take few of the ring's 16 places. n is kept in
`DIR/m{market}/feed.json` across restarts.

TEST sequencer, one host: this gateway writes every validator's ring file, so every card checks the import against the
same row this gateway chose (a gateway that fed validators different rows gets its import refused, not forged, but the
value is this gateway's). The production form is each validator's own oracle service reading the index and writing
its own rows (on its own host); not built here. Refused with --roster (validators on other hosts).
"""
import json
import os
from pathlib import Path
import struct
import threading
import time

import oracle_gateway as OG

ROW_BYTES = 64
SUBMIT_WAIT_S = 3.0          # one import's reply wait before it is sent again (oracle_gateway.REPLY_WAIT_S)
POLL_S = 0.05                # how often a pump looks at the index and the rings: not a protocol limit


def mark_import(chain_id, market, n, value):
    """The mark import request (settle/chain.cuh import_request's form, op 5)."""
    out = bytearray(OG.IMPORT_BYTES)
    out[:21] = b'amoeba/tensor/auth/v1'
    out[32:64] = chain_id
    struct.pack_into('<IIIIQQII', out, 64, OG.IMPORT_KIND, market, 0, 0, 0, 0, 64, 0)
    body = OG.HEADER_BYTES
    out[body + 1] = OG.OP_ORACLE_PRICE
    struct.pack_into('<I', out, body + 4, market)
    struct.pack_into('<QQ', out, body + 32, n, value)
    return bytes(out)


class MarkFeed:
    def __init__(self, hub, directory, test_values=None):
        """`test_values`: {symbol: value} (TEST, --mark-test), read in place of DIR/m{market}/index.json."""
        self.hub = hub
        self.dir = Path(directory).resolve()
        self.test_values = dict(test_values or {})
        self.chains = {}
        self.stopping = False
        self.errors = []
        self.state = {}               # market -> dict(n, value, tick, term) (feed.json)
        self.lock = threading.Lock()

    def mdir(self, market):
        return self.dir / f'm{market}'

    def ring_template(self, market):
        return str(self.mdir(market) / 'ring-{role}.bin')

    def ring(self, market, v):
        return self.mdir(market) / f'ring-{v}.bin'

    def environment(self, market):
        return {'TC_TERM_MARK_RING': self.ring_template(market)}

    def start(self, chains):
        for c in chains:
            if c.environment.get('TC_NODE_TIME') == '1':
                raise SystemExit('--mark: 80-byte ring rows (TC_NODE_TIME) are not written here')
            self.mdir(c.market_id).mkdir(parents=True, exist_ok=True)
            path = self.mdir(c.market_id) / 'feed.json'
            self.state[c.market_id] = json.loads(path.read_text()) if path.exists() else dict(n=0)
            self.chains[c.market_id] = c
        self.hub.log('mark-feed', markets=sorted(self.chains), dir=str(self.dir),
                     test={k: str(v) for k, v in self.test_values.items()} or None)
        for c in chains:
            threading.Thread(target=self.pump, args=(c,), name=f'mark-pump-{c.symbol}', daemon=True).start()

    def stop(self):
        self.stopping = True

    def value(self, c):
        """The market's index value now (an int in its value units), or None."""
        if c.symbol in self.test_values:
            return int(self.test_values[c.symbol])
        try:
            v = json.loads((self.mdir(c.market_id) / 'index.json').read_text()).get('value')
        except (OSError, ValueError, AttributeError):
            return None
        return int(v) if isinstance(v, (int, str)) and str(v).isdigit() else None

    def save(self, market):
        tmp = self.mdir(market) / 'feed.json.tmp'
        tmp.write_text(json.dumps(self.state[market]))
        tmp.replace(self.mdir(market) / 'feed.json')

    def post(self, c, value):
        """A new row (n + 1, value) appended whole to every validator's ring file."""
        st = self.state[c.market_id]
        n = st['n'] + 1
        row = OG.ring_row(c.market_id, OG.OP_ORACLE_PRICE, 0, n, value)
        for v in range(4):
            with open(self.ring(c.market_id, v), 'ab') as f:
                f.write(row)
                f.flush()
                os.fsync(f.fileno())
        st.update(n=n, value=value)
        self.save(c.market_id)
        c.log('mark-posted', n=n, value=value)
        return n

    def posted(self, market, v, n, value):
        """Has validator v's driver posted the row (n, value)?"""
        path = self.ring(market, v)
        try:
            count = int(Path(f'{path}.posted').read_text().strip() or 0)
            data = path.read_bytes()
        except (OSError, ValueError):
            return False
        want = OG.ring_row(market, OG.OP_ORACLE_PRICE, 0, n, value)
        rows = [data[i * ROW_BYTES:(i + 1) * ROW_BYTES] for i in range(min(count, len(data) // ROW_BYTES))]
        return want in rows

    def pump(self, c):
        """A market chain's marks: a new row when the tick moves (or the term has none yet), its import once every
        present validator posted it, sent until committed or refused."""
        while not self.stopping and not self.hub.stop.is_set():
            try:
                term = c.term
                if term is None or not term.open or (term.market.settlement or {}).get('phase', 0) != 0:
                    time.sleep(0.1)
                    continue
                value = self.value(c)
                if value is None:
                    time.sleep(POLL_S)
                    continue
                st = self.state[c.market_id]
                tick = OG.oracle_tick(term.market.book, value)
                here = term.genesis.hex()                   # this term (the table, and its mark, start empty each term)
                if st.get('term') == here and st.get('tick') == tick:
                    time.sleep(POLL_S)                      # imported this term, and the tick has not moved
                    continue
                if st.get('pending_term') != here or st.get('tick') != tick:
                    n = self.post(c, value)
                    st.update(tick=tick, pending_term=here, pending=n, pending_value=value)
                n, value = st['pending'], st['pending_value']
                if not all(self.posted(c.market_id, v, n, value) for v in range(4) if v not in (term.absent or ())):
                    time.sleep(0.02)
                    continue
                pend = self.submit(c, mark_import(term.chain, c.market_id, n, value), n)
                if pend is None:
                    continue                                # a new term: the next pass posts its row
                if pend.reply.get('admission') in (0, 1):
                    st.update(term=here)
                    self.save(c.market_id)
                    c.log('mark-imported', n=n, value=value, tick=tick, position=pend.reply.get('position'),
                          mark=OG.oracle_mark(term.market))
                else:
                    st.update(pending_term=None)            # refused (a card's ring holds another row): a new row
                    time.sleep(0.5)
            except Exception as error:  # noqa: BLE001 - logged; the pump goes on
                self.errors.append(repr(error)[:300])
                del self.errors[:-20]
                c.log('mark-pump-error', error=repr(error)[:300])
                time.sleep(0.5)

    def submit(self, c, request, n):
        """One import, sent again (the same bytes) until a reply commits it or refuses it (credit_gateway.submit)."""
        while not self.stopping and not self.hub.stop.is_set():
            term = c.term
            if term is None or not term.open or term.chain != request[32:64]:
                return None
            pend = c._submit(None, request, 'mark-import', SUBMIT_WAIT_S)
            if pend.reply is not None and pend.done.is_set() and not pend.dropped:
                if pend.reply['admission'] not in (0, 1):
                    c.log('mark-import-refused', n=n, admission=pend.reply['admission'])
                return pend
            time.sleep(0.2)
        return None

    def view(self, c):
        """The market's mark for /v1: the replay's mark and this feed's last row."""
        term = c.term
        mark = OG.oracle_mark(term.market) if term is not None else None
        st = self.state.get(c.market_id, {})
        return dict(mark=mark, feed=dict(n=st.get('n'), value=st.get('value'), tick=st.get('tick')))
