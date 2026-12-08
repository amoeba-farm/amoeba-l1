"""House worm #0 on the dev service (tensor/worm/README.md): the protocol's first maker model.

The model runs inside each market's leader process, on the card, reading the committed book in place
(the worm runtime, TC_TERM_WORM=1 with a -DTC_WORM_VIEW=1 sink). Its mailbox reaches the gateway as a
file the leader process writes. v12 has no slot section or guard on its consensus path (core B refuses
TC_MAKER_SLOTS), so on dev the gateway places the house quotes as ORDINARY signed orders of the house
account. That is a network hop and a client-side guard: a stand-in until the guard and the placement
point are wired into core B. Off unless service.py gets --house-worm.

The guard applied here is spec 2 section 3.3, in the same order, with the parameters below (spec 2
section 3.2's fields; dev values, the owner's to change):
  1. level < levels_max; 2. 0 <= price <= 1023 and 1 <= size <= max_size;
  3. the reference R present and |price - R| <= band (R absent: withdraw, spec Q4). R is the market's oracle mark (the
     last OP_ORACLE_PRICE import, as the Solana maker quoted around the index)
     when it was applied at most max_age positions ago, which the outside midpoint (best bid and ask among orders NOT of
     the house account, when both sides have one) moves by at most ANCHOR_TICKS (1); with no fresh mark, absent
     (worm.cuh reference; security finding 1, 8 December 2026);
  4. cumulative position: bids p + sum(sizes) <= position_limit, asks p - sum(sizes) >= -position_limit;
  5. post-only against the live book (a bid below the best outside ask, an ask above the best outside bid).
Placement (spec 2 section 2): the house's resting quotes are replaced whole, and only when the wanted set
differs from what rests.
"""
import hashlib
import json
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import oracle_gateway as OG

GRID = 1023


def set_environment(chain, values):
    """The worm's term environment on every bundle format the chain runs (service.Chain.formats: a shared-USDC fleet
    runs the base bundle for the activation term and the transfer bundle for every later term, each with its own
    environment), else on the chain's one environment (the stand-in's)."""
    formats = getattr(chain, 'formats', None)
    for env in ([f[1] for f in formats.values()] if formats else [chain.environment]):
        env.update(values)


@dataclass
class Guard:
    levels_max: int = 8
    band: int = 64
    max_size: int = 1000
    position_limit: int = 500
    max_age: int = 1_000_000   # positions from the state a section was computed on (the on-chain guard's max_age)


def outside_touch(resting, house):
    bids = [r['price'] for r in resting if r['side'] == 0 and r['account'] != house]
    asks = [r['price'] for r in resting if r['side'] == 1 and r['account'] != house]
    return (max(bids) if bids else None), (min(asks) if asks else None)


ANCHOR_TICKS = 1   # worm.cuh ANCHOR_TICKS: how far the outside mid may move R from the mark


def reference(resting, house, guard, mark=None, at=None):
    """R (worm.cuh reference): the oracle mark (dict tick, position: oracle_gateway.oracle_mark) when applied at most
    guard.max_age positions before `at` (the market's position; None: not checked), the outside mid moving it at most
    ANCHOR_TICKS when both sides have an outside order; else None, whatever the outside book holds (security finding 1,
    8 December 2026: two 1-lot outside orders set the bare outside mid anywhere, and the house with it)."""
    if mark is None or not (at is None or 0 <= at - mark['position'] <= guard.max_age):
        return None
    tick = min(mark['tick'], GRID)
    bid, ask = outside_touch(resting, house)
    if bid is None or ask is None:
        return tick
    return min(max((bid + ask) // 2, tick - ANCHOR_TICKS, 0), tick + ANCHOR_TICKS, GRID)


def wanted(mailbox, resting, house, position, guard, mark=None, at=None):
    """The quotes the guard keeps: [(side, price, size)], bids then asks, by level. Empty to withdraw. `mark`, `at`:
    the oracle mark and the market's position (reference)."""
    if mailbox.get('withdraw'):
        return []
    bid, ask = outside_touch(resting, house)
    ref = reference(resting, house, guard, mark, at)
    if ref is None:
        return []
    out = []
    for side, rows in ((0, mailbox.get('bids', [])), (1, mailbox.get('asks', []))):
        p = position
        for level, (price, size) in enumerate(rows):
            if level >= guard.levels_max or not size:
                continue
            if not (0 <= price <= GRID and 1 <= size <= guard.max_size):
                continue
            if abs(price - ref) > guard.band:
                continue
            q = p + size if side == 0 else p - size
            if (side == 0 and q > guard.position_limit) or (side == 1 and q < -guard.position_limit):
                continue
            if (side == 0 and ask is not None and price >= ask) or (side == 1 and bid is not None and price <= bid):
                continue
            p = q
            out.append((side, price, size))
    return out


def current(resting, house):
    return sorted((r['side'], r['price'], r['remaining']) for r in resting if r['account'] == house)


def section_of(worm_row):
    """A WORM row's (slot, seq): its section, which its WORM_PLACE rows share."""
    return struct.unpack_from('<H', worm_row, 104)[0], struct.unpack_from('<Q', worm_row, 80)[0]


def verifier(public):
    """An Ed25519 public key's check(message, signature) -> bool; None: every signature passes (a ledger's replay,
    whose sections the chain and the live replay already checked)."""
    def check(message, signature):
        if public is None:
            return True
        try:
            public.verify(signature, message)
            return True
        except Exception:
            return False
    return check


def install(market, table, slots, manifest, genesis, market_id):
    """The term's worm table on the gateway's replay of `market`: the validators' assignment (TC_TERM_WORM_SLOTS), each
    slot taking the owner's carried resting orders as the chain's does (worm_events.Table.assign)."""
    resting = (manifest.get('resting') or []) if 'executed' in manifest else []   # service.Market.of's opening book
    for s in slots:
        table.assign(s['slot'], s['owner'], s['home'], bytes.fromhex(s['model']), *s['guard'], resting=resting)
    # The card assigns its slots before the term's first range, so an OP_ORACLE_PRICE import always lands in the worm
    # table. The live gateway installs this table only when the house first sees the term (OnChain.attach), which can be
    # after the replay applied the term's mark import (oracle_gateway.apply_mark then keeps it in market.mark_table): a
    # mark already applied this term is carried over, as the card holds it. Without it the replay's R was absent where
    # the card's was the mark (card run of 8 December: outcome-mismatch notional 215 vs 0xFFFFFFFF).
    old = market.worm[0] if getattr(market, 'worm', None) is not None else market.__dict__.get('mark_table')
    if old is not None and old.mark is not None and table.mark is None:
        table.mark = old.mark
    market.worm = (table, genesis, market_id)


def install_from(directory, market, manifest):
    """A ledger's replay (service.Chain.replay_market): the worm table the live gateway recorded for the term, if any."""
    import worm_events as W
    path = directory / 'worm-slots.json'
    if not path.exists():
        return
    spec = json.loads(path.read_text())
    install(market, W.Table([verifier(None)] * W.SENDERS), spec['slots'], manifest, bytes.fromhex(spec['genesis']),
            spec['market'])


class OnChain:
    """House worm #0 through the worm guard (TC_WORM_GUARD bundles): the leader's mailbox becomes a signed WORM
    section the chain places and guards itself (docs/worm.md). The section is signed
    with validator 1's TEST hot key (traffic/fixture.py, public recipes) - a stand-in for slice 4, where validator 1's
    card signs it and sends it on its vote. The gateway's replay applies the events with traffic/worm_events.py."""
    SLOT, HOME = 0, 1

    def __init__(self, chain, account, lib, model, guard=None):
        import hashlib as _h
        self.chain, self.account, self.guard = chain, account, guard or Guard()
        self.path = chain.root / 'worm-mailbox.json'
        self.model_id = _h.sha256(Path(model).read_bytes()).digest()[:8]
        self.seen, self.seq, self.term, self.hot = None, 0, None, None
        self.counters = dict(outputs=0, sections=0, applied=0, refused=0)
        # Slice 4 (default): validator 1's card seals and signs the section and sends it on its vote; the gateway
        # only learns the rows (the follower's harness log) so its replay has every committed row's bytes.
        self.vote_mode = os.environ.get('HOUSE_WORM_GATEWAY_SIGNS') != '1'
        self.sealed_path = chain.root / 'worm-sealed.log'
        self.sealed_at = 0
        # TEST (test_credit.sh on the cards): HOUSE_WORM_TEST_QUOTES=PATH, a JSON {"bids": [[price, size], ...], "asks":
        # [...]} a test driver writes. Honoured only with HOUSE_WORM_GATEWAY_SIGNS=1 and --test-recipe-validators: every
        # HOUSE_WORM_TEST_EVERY_S (0.4) the gateway seals a section of those quotes (validator 1's TEST recipe key) in
        # place of the model's mailbox, as the stand-in's FAKE_CHAIN_WORM_QUOTES does. The model still runs on validator
        # 1; its output is not used. The card guards and places the section as any other.
        self.test_quotes = os.environ.get('HOUSE_WORM_TEST_QUOTES') or None
        if self.test_quotes and (self.vote_mode or not getattr(chain.args, 'test_recipe_validators', False)):
            raise SystemExit('HOUSE_WORM_TEST_QUOTES (TEST) needs HOUSE_WORM_GATEWAY_SIGNS=1 and --test-recipe-validators')
        self.test_every = float(os.environ.get('HOUSE_WORM_TEST_EVERY_S') or 0.4)
        self.test_next, self.test_seq = 0.0, 0
        g = self.guard
        self.slot_spec = (f'{self.SLOT}:{account}:{self.HOME}:{self.model_id.hex()}:'
                          f'{g.levels_max},{g.band},{g.max_size},{g.position_limit},{g.max_age}')
        set_environment(chain, {'TC_TERM_WORM': '1', 'TC_TERM_WORM_LIB': str(lib), 'TC_TERM_WORM_MODELS': str(model),
                                'TC_TERM_WORM_OWNERS': str(account), 'TC_TERM_WORM_MAILBOX': str(self.path),
                                'TC_TERM_WORM_SLOTS': self.slot_spec, 'TC_TERM_WORM_SEALED': str(self.sealed_path),
                                'TC_TERM_WORM_STATS': str(chain.root)})
        if not self.vote_mode:
            # The gateway signs the sections (TEST): validator 1's card seals none on its votes (worm_host.py), or the
            # chain would take two sources' sections for one slot (the later seq refuses the other ALREADY_EXECUTED).
            set_environment(chain, {'TC_TERM_WORM_VOTE': '0'})

    def attach(self, term):
        """A new term: the same slot table the validators assigned, and the committee's hot keys.

        Worm events carry the TERM's genesis id in their genesis field, not the chain id user requests sign
        (docs/transactions.md): the worm table, whose seq stops a replayed section, starts
        again each term, so a section binds its term. The hot keys are the ones the term's result certificates are
        checked with (service.py certificate_keys, from the genesis authority); the validators' private keys are
        needed only when the gateway signs sections itself (HOUSE_WORM_GATEWAY_SIGNS=1, TEST recipe validators)."""
        import worm_events as W
        publics = term.cert_keys
        if publics is None or not self.vote_mode:
            import fixture as F
            import genesis as G
            authority = (term.directory / 'genesis' / 'authority.bin').read_bytes()
            falcon = F.Falcon(G.falcon_path())
            committee = F.Chain(authority, G.ACCOUNTS, [private for private, _ in F.recipe_validators(falcon)])
            self.hot = committee.hot
            publics = publics or [k.public_key() for k in committee.hot]
        table = W.Table([verifier(p) for p in publics[:W.SENDERS]])
        with self.chain.hub.lock:              # no replay row (a mark import) between reading the old mark and the swap
            install(term.market, table, [self.slot_record()], term.manifest, term.genesis, self.chain.market_id)
        (term.directory / 'worm-slots.json').write_text(json.dumps(dict(
            slots=[self.slot_record()], genesis=term.genesis.hex(), market=self.chain.market_id)) + '\n')
        self.term = term

    def slot_record(self):
        g = self.guard
        return dict(slot=self.SLOT, owner=self.account, home=self.HOME, model=self.model_id.hex(),
                    guard=[g.levels_max, g.band, g.max_size, g.position_limit, g.max_age])

    def step_votes(self):
        """Register the rows validator 1 sealed on its votes (and their WORM_PLACE rows) as the replay's pending.
        From the term's start, not its opening: the leader places sections from range 1 on, among the bootstrap's
        grants when those take more than range 0 (their resends), and the grants after a section wait for it."""
        import worm_events as W
        c = self.chain
        with c.hub.lock:
            term = c.term
            if term is None or term.leader is None:
                return
        if term is not self.term:
            self.attach(term)
        try:
            with open(self.sealed_path, 'rb') as f:
                f.seek(self.sealed_at)
                data = f.read()
        except OSError:
            return
        end = data.rfind(b'\n') + 1
        if not end:
            return
        # Line by line: the read position moves past each line once it is taken (or skipped as malformed), never past
        # the whole chunk first, so one bad line loses nothing after it and an error retries only from that line
        # (review of 1 December, finding 9).
        at = self.sealed_at
        for line in data[:end].split(b'\n')[:-1]:
            here, at = at, at + len(line) + 1
            if not line:
                self.sealed_at = at
                continue
            try:
                row = bytes.fromhex(line.decode())
                if len(row) < W.HEAD + 4 or row[:32] != W.AUTH_DOMAIN:
                    raise ValueError('not a WORM row')
                section = section_of(row)
            except (ValueError, UnicodeDecodeError, struct.error) as error:
                c.log('house-worm-bad-line', at=here, error=str(error)[:120])
                self.sealed_at = at
                continue
            if row[32:64] != term.genesis:
                self.sealed_at = at
                continue                                   # a row of an earlier term
            # The section's rows in their chain order (the leader places them together, at consecutive positions),
            # each marked with its section (slot, seq): the replay skips no position as another client's while one
            # has no reply row (service.Chain.adopted_waiting), and drops a section a newer one overtook unplaced.
            group = []
            try:
                places = W.places_for(row)
            except (ValueError, IndexError, struct.error) as error:
                c.log('house-worm-bad-line', at=here, error=str(error)[:120])
                self.sealed_at = at
                continue
            for r, what in [(row, 'worm-vote')] + [(p, 'worm-place') for p in places]:
                identity = hashlib.sha256(r).digest()
                p = c.make_pending(identity, r, self.account, what)
                p.sent = time.monotonic()                      # not sent by the gateway: the clock of its wait
                p.worm = section + (struct.unpack_from('<I', r, 64)[0],)
                group.append(p)
            c.adopt(group)
            self.sealed_at = at
            self.counters['sections'] += 1

    def step(self):
        import struct as _s
        import worm_events as W
        c = self.chain
        if self.vote_mode:
            return self.step_votes()
        m = None
        try:
            m = self.test_mailbox() if self.test_quotes else json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if not m or m.get('seq') == self.seen:
            return
        self.seen = m.get('seq')
        self.counters['outputs'] += 1
        with c.hub.lock:
            term = c.term
            if not (term and term.open):
                return
            if m['input_position'] is None:
                # TEST quotes: only while the market is Open (no quote can rest once it closed; on the cards a Final
                # market's every commit takes seconds, and a section every 0.4 s there only queued behind them).
                if (term.market.settlement or {}).get('phase', 0) != 0:
                    return
                m['input_position'] = term.market.position     # the state the replay has applied
        if term is not self.term:
            self.attach(term)
        self.seq += 1
        row = W.encode_worm(term.genesis, c.market_id, self.account, self.seq, self.HOME, self.SLOT,
                            _s.pack('<Q', int(m['model'], 16)), int(m['input_position']),
                            [tuple(q) for q in m['bids']], [tuple(q) for q in m['asks']],
                            self.hot[self.HOME].sign, withdraw=bool(m['withdraw']),
                            digest=bytes.fromhex(m['digest']))
        places = []
        for place in W.places_for(row):
            p = c.make_pending(hashlib.sha256(place).digest(), place, self.account, 'worm-place')
            p.sent = time.monotonic()
            p.worm = section_of(row) + (W.PLACE_KIND,)
            places.append(p)
        c.adopt(places)
        self.counters['sections'] += 1
        pend = c.submit(self.account, row, 'worm')
        ok = pend.reply is not None and pend.reply.get('admission') == 0
        self.counters['applied' if ok else 'refused'] += 1

    def test_mailbox(self):
        """TEST (HOUSE_WORM_TEST_QUOTES): a mailbox of the test driver's quotes once every test_every seconds (a new
        seq each time, as the stand-in seals one every FAKE_CHAIN_WORM_EVERY_S whether the quotes changed or not); None
        between, or while the file is missing. The active model's id, no withdraw flag, a zero digest; the input
        position is filled in by step (the replay's)."""
        now = time.monotonic()
        if now < self.test_next:
            return None
        wanted = json.loads(Path(self.test_quotes).read_text())
        self.test_next = now + self.test_every
        self.test_seq += 2                                      # a mailbox seq (even: finished)
        return dict(seq=self.test_seq, model=f'{int.from_bytes(self.model_id, "little"):016x}', input_position=None,
                    withdraw=False, bids=[list(q) for q in wanted.get('bids', [])],
                    asks=[list(q) for q in wanted.get('asks', [])], digest='00' * 32)

    def run(self):
        while not self.chain.hub.stop.is_set():
            try:
                self.step()
            except Exception as error:
                self.chain.log('house-worm-error', error=str(error))
            time.sleep(0.05)

    def start(self):
        threading.Thread(target=self.run, daemon=True, name=f'house-worm-chain-{self.chain.symbol}').start()


class HouseWorm:
    def __init__(self, chain, account, lib, model, ops, guard=None):
        self.chain, self.account, self.guard = chain, account, guard or Guard()
        self.op_limit, self.op_cancel = ops   # the gateway's request encoders' op codes (fixture.py)
        self.path = chain.root / 'worm-mailbox.json'
        self.seen = None
        self.counters = dict(outputs=0, requotes=0, placed=0, cancelled=0, refused=0, withdrawn=0)
        set_environment(chain, {'TC_TERM_WORM': '1', 'TC_TERM_WORM_LIB': str(lib), 'TC_TERM_WORM_MODELS': str(model),
                                'TC_TERM_WORM_OWNERS': str(account), 'TC_TERM_WORM_ROLES': '0',
                                'TC_TERM_WORM_MAILBOX': str(self.path)})

    def read(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None

    def step(self):
        c = self.chain
        m = self.read()
        if not m or m.get('seq') == self.seen:
            return
        self.seen = m.get('seq')
        self.counters['outputs'] += 1
        with c.hub.lock:
            if not (c.term and c.term.open):
                return
            resting = c.term.market.resting()
            position = c.term.market.book.rows[self.account][0]
            mark, at = OG.oracle_mark(c.term.market), c.term.market.book.pos
        want = wanted(m, resting, self.account, position, self.guard, mark, at)
        have = current(resting, self.account)
        if sorted(want) == have:
            return
        self.counters['requotes'] += 1
        if not want:
            self.counters['withdrawn'] += 1
        for r in [r for r in resting if r['account'] == self.account]:
            with c.hub.lock:
                request = c.trade(self.account, self.op_cancel, r['side'], r['price'], 0, r['position'])
            self.tally(c.submit(self.account, request, 'cancel'), 'cancelled')
        for side, price, size in want:
            with c.hub.lock:
                request = c.trade(self.account, self.op_limit, side, price, size)
            self.tally(c.submit(self.account, request, 'limit'), 'placed')

    def tally(self, pend, what):
        if pend.reply is not None and pend.reply.get('admission') == 0:
            self.counters[what] += 1
        else:
            self.counters['refused'] += 1

    def run(self):
        while not self.chain.hub.stop.is_set():
            try:
                self.step()
            except Exception as error:  # logged, never fatal to the gateway
                self.chain.log('house-worm-error', error=str(error))
            time.sleep(0.05)

    def start(self):
        threading.Thread(target=self.run, daemon=True, name=f'house-worm-{self.chain.symbol}').start()


def selftest():
    """The guard and the placement rule against hand-made books (no chain)."""
    house = 9
    book = [dict(position=1, account=1, side=0, price=500, remaining=5),
            dict(position=2, account=2, side=1, price=504, remaining=5),
            dict(position=3, account=house, side=0, price=501, remaining=10)]
    m = dict(seq=2, withdraw=False, bids=[[501, 10], [500, 20], [430, 30], [499, 0]],
             asks=[[503, 10], [504, 2000], [505, 600], [506, 30]])
    g = Guard(band=64, max_size=1000, position_limit=500)
    m502 = dict(tick=502, n=1, position=1)                                              # the mark at the outside mid
    w = wanted(m, book, house, 0, g, m502, at=3)
    assert w == [(0, 501, 10), (0, 500, 20), (1, 503, 10), (1, 506, 30)], w   # 430: band; 2000: size; 600: position
    assert [x for x in wanted(m, book, house, 485, g, m502, 3) if x[0] == 0] == [(0, 501, 10)]       # 485 + 10 fits, + 20 does not
    assert wanted(dict(m, withdraw=True), book, house, 0, g, m502, 3) == []
    assert wanted(m, book, house, 0, g) == []                                           # two-sided, no mark: R absent
    crossing = dict(m, bids=[[504, 5]], asks=[[500, 5]])
    assert wanted(crossing, book, house, 0, g, m502, 3) == []                           # post-only
    assert current(book, house) == [(0, 501, 10)]
    # The oracle mark (worm.cuh reference): R is the mark, fresh within max_age positions; a two-sided outside book moves
    # it at most a tick; no fresh mark: withdraw.
    ladder = dict(seq=4, withdraw=False, bids=[[599 - l, 10 * (l + 1)] for l in range(8)],
                  asks=[[601 + l, 10 * (l + 1)] for l in range(8)])
    mark = dict(tick=600, n=3, position=40)
    alone = [r for r in book if r['account'] == house]
    assert wanted(ladder, alone, house, 0, g) == []                                     # no mark: R absent
    w = wanted(ladder, alone, house, 0, g, mark, at=50)
    assert len(w) == 16 and w[0] == (0, 599, 10) and w[8] == (1, 601, 10), w
    assert wanted(ladder, alone, house, 0, g, mark, at=40 + g.max_age + 1) == []      # past max_age: absent
    # asks only (the outside ask 504): R the mark 600; every bid would cross 504 (post-only), the asks rest
    assert wanted(ladder, [r for r in book if r['side'] == 1 and r['account'] != house], house, 0, g, mark, at=50) == \
        [(1, 601 + l, 10 * (l + 1)) for l in range(8)]
    assert reference(book, house, g, mark, at=50) == 599                # two-sided at 500/504, mark 600: held at mark - 1
    assert reference(book, house, g, dict(mark, tick=503), at=50) == 502                # within a tick: the outside mid
    # Security finding 1: X's 1-lot pair far above the mark, then far below; the house's ladder (worm.py house0_policy:
    # level l at R -+ (l + 1)) stays at the mark, so Y never sells to it above the mark nor buys from it below.
    for pair, net in (((1000, 1002), 0), ((10, 12), 300)):
        x = [dict(position=7, account=3, side=0, price=pair[0], remaining=1),
             dict(position=8, account=3, side=1, price=pair[1], remaining=1)]
        r = reference(x, house, g, mark, at=50)
        assert r in (599, 601), r
        lad = dict(seq=6, withdraw=False, bids=[[r - 1 - l, 10] for l in range(8)], asks=[[r + 1 + l, 10] for l in range(8)])
        w = wanted(lad, x, house, net, g, mark, at=50)
        assert w and all(abs(p - 600) <= g.band for _, p, _ in w), w
        assert all(p <= 600 for s_, p, _ in w if s_ == 0) and all(p >= 600 for s_, p, _ in w if s_ == 1), w
        assert {s_ for s_, _, _ in w} == {0 if pair[0] > 600 else 1}, w   # the side facing X's pair: post-only
    late_install_selftest()
    print(json.dumps(dict(house_worm_selftest='passed')))


def late_install_selftest():
    """The card run of 8 December (test_credit.sh, --mark-test RAMX=43000000): the term's mark import applied at
    position 3, before the house first saw the term and installed its worm table (OnChain.attach); worm rows from
    position 6 on. The card's table held the mark from its import (slots are assigned before the first range), so R is
    215; the replay must say the same, not absent."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'traffic'))
    import worm_events as W
    from oracle import Book
    house, model, genesis = 9, b'\x22' * 8, bytes(range(32))
    market = SimpleNamespace(book=Book(2000, 200_000, 0, accounts=16))
    for a in range(16):
        market.book.rows[a][1] = 10 ** 12
    market.book.pos = 2
    out = OG.apply_mark(market, 3, 1, 43_000_000)                    # no worm table yet: market.mark_table holds it
    assert out['notional'] == 215 and OG.oracle_mark(market) == dict(tick=215, n=1, position=3), out
    market.book.pos = 5
    g = Guard()
    install(market, W.Table([verifier(None)] * W.SENDERS),
            [dict(slot=0, owner=house, home=1, model=model.hex(),
                  guard=[g.levels_max, g.band, g.max_size, g.position_limit, g.max_age])], {}, genesis, 1)
    assert OG.oracle_mark(market) == dict(tick=215, n=1, position=3)  # carried into the worm table
    row = W.encode_worm(genesis, 1, house, 1, 1, 0, model, market.book.pos, [(214, 10)], [(216, 10)],
                        lambda message: bytes(64))
    adm, head = W.apply(market.book, market.worm[0], genesis, 1, row)
    assert adm == W.APPLIED and head[0] == 6 and head[5] == 215 and head[3] == 2, (adm, head)


if __name__ == '__main__':
    selftest()
