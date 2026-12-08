"""The oracle and settlement on the service gateway (docs/oracle.md; the
design: docs/oracle.md).

The owner's fixed decisions: the oracle's rules are the Solana oracle's (Heads v2), unchanged, and they run on the
processor (tensor/model: both lists); the cards only import the values they need. The lists' events are ordered by
the market chain's own consensus as opaque 32-byte digests: each validator's service says "I hold batch D" with four
ordinary cancels from its note account (notes; a cancel that matches nothing: NOT_FOUND, a position, no state
change), and a batch is accepted where the notes of distinct validators reach the quorum weight. No second consensus,
no sequencer. Time is leader-stamped (the host clock stands in for the validator's own). A market settles on the
weighted median of the admitted claims over the 7 calendar days before its expiry, else on the stakers' fallback value;
the CPU side decides the value, the card pays every account in one step given it (the sink's settle_scalar), the
gateway's replay (traffic/oracle.py Book) is the cross-check.

Per market chain this module:
- keeps the market's definition (markets.json in --oracle DIR: product, expiry, the card's terms, the tolerance, the
  services' clock and the fetcher stand-in's scenario; written once, never changed by a restart);
- runs one service a validator (model/src/bin/tensor-oracle-svc.rs), each with its own note key and Falcon root (files
  of mode 600 under DIR/v{V}; never printed), its own batch store, ring file (the validator's driver posts it into the
  card's import ring: TC_TERM_ORACLE_RING, pinned/bundle/driver/oracle_ring.py) and outbox;
- opens each service's note account on the chain (KEY, KEY, OPEN with its root, then GRANT of its note session), as a
  browser opens one;
- submits the notes and imports the services leave in their outboxes, as any client's requests (the leader places an
  import only when its own ring holds the row, and ends the range with it);
- appends every committed note and import, at its chain position, to the chain's feed (what the services read: the
  committed stream as far as it concerns them);
- replays imports in the gateway's Market (apply_import) and shows the oracle and the settlement under /v1.

With validators on separate hosts (service.py --roster; docs/runtime.md)
each validator's service runs on its validator's host, started by that host's agent through the hub
(multihost.Services), its note key made there (the gateway gets its public key only), its ring file beside its
driver; its store, outbox and status and the chain's feed, log and configuration are mirrored between the oracle
directory here and the one there (paths relative to it, so the same configuration serves both). The services on this
host run as before.

The services trust the gateway for transport only: each checks every note's signature against the validator's note
key (a forged note counts for nothing), and each card checks every import against its own ring. What they take from
the gateway is the notes' committed positions: a gateway that withheld or reordered notes could stall or skew
acceptance between validators (then a card's ring lacks a row and its import is refused there), not forge one. Each
service reading its own validator's archive instead is a follow-up (the doc's list).
"""
import calendar
import contextlib
import fcntl
import hashlib
import json
import os
import signal
import struct
import subprocess
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

IMPORT_KIND = 7
PRICE_OP = 5                 # settle/chain.cuh OP_ORACLE_PRICE: the house worm's mark (--oracle-mark)
OP_CLOSE, OP_SETTLE = 3, 4
# The credit import (docs/markets.md; credit_gateway.py): the pool's line for a market, its
# rows in the credit services' ring files, imported as close and settle are (value at body offset 40, source 0).
OP_CREDIT = 7
# The oracle mark (settle/chain.cuh OP_ORACLE_PRICE; crates/tensor-gpu/worm/worm.cuh Mark): the worm guard's reference
# while the book is not two-sided. n = the feed's position (strictly increasing), value at
# body offset 40 = the index in the market's value units (its tick: settle::oracle_tick), source 0. TC_WORM_GUARD
# builds only (mark_feed.py).
OP_ORACLE_PRICE = 5
MARK_NOT_NEWER = 17          # worm.cuh: a mark import whose n is not above the mark's (refused, its position taken)
# Oracle cash (docs/oracle.md): the payout import (op 8, its payee in the body's account field,
# n = oracle_out after it, the amount as its value) and the account's own cash request into the oracle (cash op 11).
OP_ORACLE_OUT, OP_ORACLE_IN = 8, 11
CASH_KIND = 9                # auth_wire.cuh CASH: a root-signed cash request
VALUED = (OP_SETTLE, OP_CREDIT, OP_ORACLE_PRICE, OP_ORACLE_OUT)
TRADE, OP_CANCEL = 3, 2
IMPORT_WAITING = 32
IMPORT_BYTES = 104 + 64 + 2
HEADER_BYTES = 104
NOTE_PIECES = 4
PHASES = {0: 'open', 1: 'closed', 2: 'settled'}
# PARAMETER, TEST value (docs/oracle.md): how far a batch's oracle node may be
# stamped ahead of a service's clock for it to note the batch. A genesis parameter (markets.json "tolerance_ms"),
# the owner's to set.
TOLERANCE_MS = 5000
REPLY_WAIT_S = 3.0
# How many times the pump sends one oracle price (op 5) before passing over it unanswered (about a minute): a leader
# whose ring lacks the row drops the import with no reply, so it is never committed and never refused. Seen on the
# live box, 7 December 2026: after a re-anchor the leader's service's first price (n 8) was in no card's ring, and its
# pump sent it forever (1,000,000 tries), holding every later note and price; the books stayed empty. Close and settle
# are sent until they commit, as before.
PRICE_TRIES = 20
# A quarterly period lists only before the first sample instant of the window before its 7-day settlement window
# (tensor/model/src/oracle/contracts.rs list_contract: about 14 days before expiry): the log starts at least this long
# before the expiry it settles.
LISTING_LEAD_S = 16 * 86_400
# Users' own oracle calls (tensor/model/src/user.rs, docs/oracle.md): a call note is four cancels
# at (BID, CALL_PRICE + i, qty 0) carrying the request's digest, signed by the user's session.
CALL_PRICE, CALL_PIECES, BID = 8, 4, 0
CALL_DOMAIN = b'amoeba/tensor/oracle-user-request/v1'
MAX_CALL_BYTES = 4096


def call_piece(request):
    """(piece index, its eight bytes) when `request` is a TRADE cancel of the call note form, else None."""
    if len(request) < HEADER_BYTES + 64 or struct.unpack_from('<I', request, 64)[0] != TRADE \
            or struct.unpack_from('<I', request, 96)[0] != 64:
        return None
    b = request[HEADER_BYTES:HEADER_BYTES + 64]
    price, qty = struct.unpack_from('<II', b, 12)
    if b[1] != OP_CANCEL or b[2] != BID or qty or not CALL_PRICE <= price < CALL_PRICE + CALL_PIECES:
        return None
    return price - CALL_PRICE, b[32:40]


def call_digest(request_bytes):
    return hashlib.sha256(CALL_DOMAIN + request_bytes).digest()


# ---- the import row (settle/chain.cuh parse_import; tensor/model/src/pipe.rs import_row) ---------------------------
def import_row(request):
    """(market, op, source, n, value) of a close, settle, credit or mark import, or None (settle::parse_import's form; a
    credit or mark import's side is 0)."""
    if len(request) != IMPORT_BYTES or request[:21] != b'amoeba/tensor/auth/v1' or any(request[21:32]):
        return None
    kind, market, account, pad = struct.unpack_from('<IIII', request, 64)
    nonce, session, body, pad2 = struct.unpack_from('<QQII', request, 80)
    if kind != IMPORT_KIND or account or nonce or session or body != 64 or pad or pad2 or request[168:170] != b'\0\0':
        return None
    b = request[HEADER_BYTES:HEADER_BYTES + 64]
    op, side = b[1], b[2]
    if b[0] != 0 or op not in (OP_CLOSE, OP_SETTLE, OP_CREDIT, OP_ORACLE_PRICE, OP_ORACLE_OUT) or \
            struct.unpack_from('<I', b, 4)[0] != market:
        return None
    if op in (OP_CREDIT, OP_ORACLE_PRICE, OP_ORACLE_OUT) and side:
        return None
    if op != OP_ORACLE_OUT and struct.unpack_from('<I', b, 8)[0]:
        return None          # only a payout names an account
    n = struct.unpack_from('<Q', b, 32)[0]
    value = struct.unpack_from('<Q', b, 40)[0] if op in VALUED else 0
    return market, op, side if op == OP_SETTLE else 0, n, value


def import_account(request):
    """The payee an oracle payout import names (the body's account field; 0 in every other import)."""
    return struct.unpack_from('<I', request, HEADER_BYTES + 8)[0]


def ring_row(market, op, source, n, value, account=0):
    """settle::RingRow (64 bytes; service.rs Row::bytes): an oracle payout's payee in reserved bytes 0..4."""
    return struct.pack('<IBBxxQQI', market, op, source if op == OP_SETTLE else 0, n,
                       value if op in VALUED else 0, account if op == OP_ORACLE_OUT else 0) + bytes(36)


def apply_import(market, position, request):
    """A close or settle import the chain applied (its card's ring held the row), in the gateway's replay: the Book's
    own close (empties the book) and settle (every row collateral + net x per lot, net 0; per lot from the card's
    terms), the outcome the card gives (rested = orders removed, notional = their lots; MARKET_CLOSED for a close when
    not Open, a settle when Final), and the market's settlement record as the sink keeps it."""
    row = import_row(request)
    if row is None:
        raise RuntimeError(f'position {position}: an import the replay cannot read')
    _, op, source, n, value = row
    book = market.book
    if op == OP_ORACLE_PRICE:
        return apply_mark(market, position, n, value)
    if op == OP_ORACLE_OUT:
        # The oracle's payout (docs/oracle.md): the Book's own rule; notional = the amount.
        out = book.apply(('oracle_out', import_account(request), n, value))
        book.fills = []
        if book.pos != position:
            raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
        return dict(kind='oracle-out', **dict(zip(('status', 'reason', 'fills', 'filled', 'rested', 'notional'), out)))
    if op == OP_CREDIT:
        # The credit import (docs/markets.md): the Book's own rule; notional = L'.
        out = book.apply(('credit', value))
        book.fills = []
        if book.pos != position:
            raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
        return dict(kind='credit', **dict(zip(('status', 'reason', 'fills', 'filled', 'rested', 'notional'), out)))
    before = [list(r[:2]) for r in book.rows] if op == OP_SETTLE else None
    lent = book.credit_limit
    out = book.apply(('close',) if op == OP_CLOSE else ('settle', value))
    book.fills = []
    if book.pos != position:
        raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
    status, reason, fills, filled, rested, notional = out
    if status == 0:
        if op == OP_CLOSE:
            market.settlement = dict(phase=1, source=0, n=n, value=0, k=0, s=0)
        else:
            market.settlement = dict(phase=2, source=source, n=n, value=value, k=book.k, s=book.s)
            # Every account's payout (net x per lot), kept for the account views; the rule's own check: cash conserved.
            market.payouts = {a: net * book.s for a, (net, _) in enumerate(before) if net}
            total_before = sum(c for _, c in before)
            total_after = sum(r[1] for r in book.rows)
            # With a credit line (section 2.5) the owner's row gives the line back: the total falls by L, or by the
            # owner's whole payout P when that is short of L (then D = L - P).
            given = lent - book.short_d
            if total_before - given != total_after or total_after != book.total or any(r[0] for r in book.rows) or \
                    any(r[1] < 0 for r in book.rows):
                raise RuntimeError(f'position {position}: the settlement does not conserve cash or leaves a position')
    return dict(kind='close' if op == OP_CLOSE else 'settle', status=status, reason=reason, fills=fills,
                filled=filled, rested=rested, notional=notional)


def oracle_tick(book, value):
    """settle::oracle_tick: floor((value - lo_value) / value_per_tick) held to [0, 1023], 0 at or below lo_value."""
    return 0 if value <= book.lo else min((value - book.lo) // book.vpt, 1023)


def apply_mark(market, position, n, value):
    """A mark import (OP_ORACLE_PRICE) the chain applied, in the gateway's replay (settle/chain_auth.cuh apply_import
    with TC_WORM_GUARD): MARKET_CLOSED unless Open, MARK_NOT_NEWER unless n is above the mark's; else the mark is the
    value's tick at this position (the worm table's, when the replay has one, else the market's own record) and the
    outcome's notional is the tick. Nothing else changes."""
    import worm_events as W
    book = market.book
    table = market.worm[0] if getattr(market, 'worm', None) is not None else None
    if table is None:
        table = market.__dict__.setdefault('mark_table', W.Table([]))   # the mark alone (no slots in this replay)
    book.pos += 1
    book.fills = []
    if book.pos != position:
        raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
    reason = 14 if book.phase else table.mark_reason(n)           # 14: MARKET_CLOSED (settle.cuh)
    tick = 0
    if not reason:
        tick = oracle_tick(book, value)
        table.set_mark(tick, n, position)
    return dict(kind='mark', status=1 if reason else 0, reason=reason, fills=0, filled=0, rested=0, notional=tick)


def oracle_mark(market):
    """The market's oracle mark in the replay: dict(tick, n, position) or None."""
    table = market.worm[0] if getattr(market, 'worm', None) is not None else getattr(market, 'mark_table', None)
    m = table.mark if table is not None else None
    return None if m is None else dict(tick=m.tick, n=m.n, position=m.position)


# ---- the market's definition ---------------------------------------------------------------------------------------
def next_quarter(ts):
    """The first quarter boundary (UTC: 1 January, April, July, October) after `ts` (oracle stakers.rs next_quarter)."""
    t = datetime.fromtimestamp(ts + 1, tz=timezone.utc)
    q = (t.month - 1) // 3 + 1
    year, month = (t.year + 1, 1) if q == 4 else (t.year, 3 * q + 1)
    return calendar.timegm((year, month, 1, 0, 0, 0))


# The board's base in a new definition (markets.json `base`, tensor-oracle-svc make-log --base): the contract's value at
# its listing, 100 at 6 decimals (the Solana board's: futures/ops/src/rollover.rs), tick 500 on genesis.TERMS. A
# definition made before it has none: its log was made at the model's default, 1,000,000 (tensor/model/src/feed.rs BASE).
BASE = 100_000_000
DEFAULT_BASE = 1_000_000


class TermsMismatch(ValueError):
    """markets.json defines a market at other terms than its chain's manifest."""


def definitions(directory, symbols, terms, test=None, live=False):
    """markets.json in the oracle directory: each market's definition, made once (a quarterly period expiring at the
    next quarter boundary after the chain's oracle starts, the chain's terms, the board's base (BASE), the TEST
    tolerance) and never changed by a restart. `terms` are the chain's (its manifest's; genesis.TERMS for a chain with
    no term yet): a definition at other terms is refused (TermsMismatch), never rewritten, since its log, listing and
    imports are in its own terms' units (a chain started again at new terms takes a new oracle directory). `test` (TEST, stand-in runs only): {expiry_in_s, speed, scenario}: a log that starts LISTING_LEAD_S before an
    expiry, run at `speed` so the expiry comes `expiry_in_s` from now.

    `live` (service.py --oracle-feed): the scenario is "live" (the index reporter's values, index_feed.py; no fake
    prices). A market defined before on the test sequencer's fake prices switches once, on the operator's flag: same
    market, same expiry, a new log (lists-live.log) from now, recorded as `live_since` (its earlier fake-feed log and
    batches stay where they are, unused)."""
    path = Path(directory) / 'markets.json'
    have = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    now = int(time.time())
    for symbol, market_id in symbols:
        if symbol in have:
            d = have[symbol]
            if list(d['terms']) != list(terms):
                raise TermsMismatch(f'{path}: {symbol} is defined at the terms {d["terms"]}, its chain is at {list(terms)}: '
                                    'a chain at new terms takes a new oracle directory')
            if live and not test and d.get('scenario') != 'live' and d.get('clock', 'host') == 'host':
                d.update(scenario='live', t0=now, live_since=now, fake_feed_until=now)
                changed = True
            continue
        if test:
            expiry = next_quarter(now)
            t0 = expiry - LISTING_LEAD_S
            speed = int(test['speed'])
            # The test clock: at this wall time the log is at expiry - expiry_in_s * speed.
            log_now = expiry - int(test['expiry_in_s']) * speed
            clock = f"test:{now * 1000}:{log_now * 1000}:{speed}"
            scenario = test.get('scenario', 'oracle')
            extra = {'test_users': test['users']} if test.get('users') else {}
        else:
            # The quarterly period expiring at the next quarter boundary, if it can still list (the listing comes before
            # the first sample of the window before the 7-day window: about 14 days before expiry); else the next.
            expiry = next_quarter(now)
            if expiry - now < LISTING_LEAD_S:
                expiry = next_quarter(expiry)
            t0, clock, scenario = now, 'host', 'live' if live else 'oracle'
            extra = {}
        # The fake feed starts mid-grid of the card's terms (lo + 511 ticks), so the settled value pays something.
        have[symbol] = dict(market=market_id, product=symbol, expiry=expiry, terms=list(terms), t0=t0, base=BASE,
                            level=terms[0] + 511 * terms[1],
                            tolerance_ms=TOLERANCE_MS, clock=clock, scenario=scenario, seed=7,
                            note='expiry: the quarterly period the market settles on (the next quarter boundary when '
                                 'the oracle started); tolerance_ms: a TEST value, the owner sets it; clock "host": the '
                                 'host clock stands in for the validator\'s own; the events are the test sequencer\'s '
                                 '(fake prices)', **extra)
        changed = True
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(have, indent=1, sort_keys=True))
        tmp.replace(path)
    return have


class NoReply(RuntimeError):
    """submit_one: every try went unanswered (or was dropped), none committed."""


ALREADY_EXECUTED = 14   # the admission of a request the chain already executed (the same bytes, a repeat)


class Refused(RuntimeError):
    def __init__(self, what, admission):
        super().__init__(f'{what}: refused (admission {admission})')
        self.admission = admission


# A validator's key files (DIR/v{V}: note.seed, root.key, root.pub) are shared by every market's oracle, and on a fresh
# directory the markets' threads make them at the same moment (dev's first start, 1 December: one shared `.tmp` name,
# so the second os.replace found its file already renamed and two markets never started their services). Every read and
# write of them holds the directory's lock: a flock on DIR/v{V}/.lock (other processes) under one process-wide lock
# (other threads of this one; also what keeps two descriptors of one process from racing).
_KEY_FILES = threading.Lock()


@contextlib.contextmanager
def key_dir_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with _KEY_FILES:
        fd = os.open(directory / '.lock', os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def durable_replace(path, data, mode):
    """`data` into `path` through a temporary file of its own (unique name), synced, renamed, the directory synced."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def secret_file(path, make):
    """A key file of mode 600, made once by `make()` (under its directory's lock: one maker, every caller the same
    bytes); its bytes are returned and never printed."""
    path = Path(path)
    with key_dir_lock(path.parent):
        if not path.exists():
            durable_replace(path, make(), 0o600)
        return path.read_bytes()


def kill_leftovers(pids_path, oracle_dir=None):
    """Services a killed gateway left running (pids.json): stopped before new ones start, so two never share a store.
    Only a process whose command line is a tensor-oracle-svc of this directory is touched (its paths are relative to
    the oracle directory, its working directory)."""
    try:
        pids = json.loads(Path(pids_path).read_text())
    except (OSError, ValueError):
        return
    mdir = Path(pids_path).parent
    for pid in pids:
        try:
            cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
            cwd = os.readlink(f'/proc/{pid}/cwd')
        except OSError:
            continue
        ours = str(mdir).encode() in cmdline or (
            oracle_dir is not None and os.path.abspath(cwd) == os.path.abspath(oracle_dir)
            and f'{mdir.name}/'.encode() in cmdline)
        if b'tensor-oracle-svc' in cmdline and ours:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


class ChainOracle:
    """One market chain's oracle: its definition, four services, their note accounts, the feed and the outboxes."""

    def __init__(self, chain, directory, service_binary, definition, falcon_factory, sessions=None):
        self.c = chain
        self.dir = Path(directory)
        self.mdir = self.dir / f'm{chain.market_id}'
        self.mdir.mkdir(parents=True, exist_ok=True)
        self.binary = Path(service_binary) if service_binary else None
        self.d = definition
        self.falcon_factory = falcon_factory
        self.lock = threading.Lock()
        self.procs = {}             # validator -> Popen
        self.chain_hex = None       # the chain the services run for
        self.notes = {}             # (account, session) -> validator, for the feed
        self.feed = None
        self.feed_positions = 0
        self.ready = threading.Event()
        self.errors = []
        self.pumps = []
        # LIVE (the reporter's values): a log of its own beside the fake feed's, a chain directory of its own and the
        # reporter's inbox (index_feed.py writes it; the leader's service reads it: tensor_model::intake).
        self.live = definition.get('scenario') == 'live'
        self.log_path = self.mdir / ('lists-live.log' if self.live else 'lists.log')
        self.inbox = self.mdir / 'inbox.txt'
        # The house worm's mark (service.py --oracle-mark; a TC_WORM_GUARD bundle that takes op 5): the services put
        # the contract's live value in their ring files as oracle price rows (op 5) and the leader's imports them
        # (tensor_model::pipe::Pipe::price_row), each validator's on its own host like the close and the settle.
        args = getattr(chain, 'args', None)
        self.prices = bool(getattr(args, 'oracle_mark', False)) and self.live
        self.price_max_age = getattr(args, 'oracle_mark_max_age', None)
        self.reference = None       # what make-log printed: the rows the whole log gives (stand-in checks)
        self.stopping = False
        self.remote_services = None # multihost.Services, for the validators on other hosts (--roster)
        self.note_publics = {}      # validator -> its note key's public half, from its host

    # -- validators on separate hosts --
    def placement(self):
        """{validator: host} of the services that run on another host than this gateway's: with a roster, each beside
        its validator. Without one, none (all four here, as before)."""
        roster = getattr(getattr(self.c, 'args', None), 'roster', None)
        if not roster:
            return {}
        import multihost as MH  # noqa: PLC0415
        view = MH.Roster.load(roster).market(self.c.market_id)
        return {v: view.endpoints[v]['host'] for v in range(4) if view.endpoints[v]['host'] != view.hub['host']}

    def remote(self):
        if self.remote_services is None or self.remote_services.lost():
            import multihost as MH  # noqa: PLC0415
            self.remote_services = MH.Services(self.c.args.roster, f'oracle-m{self.c.market_id}')
        return self.remote_services

    def rel(self, path):
        """A path in the oracle directory as the services name it: relative to it (their working directory), so the
        configuration and the arguments are the same on every host."""
        return os.path.relpath(path, self.dir)

    def mirror(self, cdir, v):
        """What a service on another host shares with this directory (multihost.MirrorSide): down, the lists' log, the
        chain's configuration and the other services' batches; replica, the feed; up, its own batches, outbox and
        status. Never its note key or its ring file (that one is its driver's, on its host)."""
        c = self.rel(cdir)
        return dict(local=str(self.dir), remote='{oracle}',
                    down=[self.rel(self.log_path), f'{c}/pipe.conf'] + [f'{c}/v{u}/batches/*' for u in range(4) if u != v]
                    + ([self.rel(self.inbox)] if self.live else []) + [f'{c}/calls/*'],
                    replica=[f'{c}/feed.bin'],
                    up=[f'{c}/v{v}/batches/*', f'{c}/v{v}/outbox/*.bin', f'{c}/v{v}/status.json'])

    # -- paths --
    @property
    def ring_template(self):
        return str(self.mdir / 'ring-{role}.bin')

    def ring(self, v):
        return self.mdir / f'ring-{v}.bin'

    def vdir(self, v):
        return self.dir / f'v{v}'

    def cdir(self, chain_hex=None):
        return self.mdir / f'chain-{(chain_hex or self.chain_hex)[:16]}{"-live" if self.live else ""}'

    def environment(self):
        """The term's switch (every validator's driver of this market): the services' ring files."""
        return {'TC_TERM_ORACLE_RING': self.ring_template}

    def log(self, event, **fields):
        self.c.log(event, **fields)

    # -- keys --
    def note_key(self, v):
        """(private key or None, public bytes): validator v's note key; made on its host when its service runs there
        (only the public half comes here)."""
        host = self.placement().get(v)
        if host is not None:
            if v not in self.note_publics:
                self.note_publics[v] = bytes.fromhex(self.remote().ask(host, 'note-key', validator=v)['public'])
            return None, self.note_publics[v]
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        seed = secret_file(self.vdir(v) / 'note.seed', lambda: os.urandom(32))
        key = Ed25519PrivateKey.from_private_bytes(seed)
        return key, key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def root_key(self, v):
        """Validator v's oracle account root (Falcon-512), made once: the private key in root.key (mode 600), its public
        key in root.pub. One unit under the directory's lock: root.pub is written first and root.key last, so a root.key
        always has its own root.pub beside it (a maker stopped between the two leaves no root.key, and the next one makes
        both again); readers hold the same lock."""
        d = self.vdir(v)
        with key_dir_lock(d):
            if not (d / 'root.key').exists():
                with self.c.falcon_lock:
                    sk, pk = self.falcon_factory().keygen(os.urandom(48))
                durable_replace(d / 'root.pub', pk, 0o644)
                durable_replace(d / 'root.key', sk, 0o600)
            return (d / 'root.key').read_bytes(), (d / 'root.pub').read_bytes()

    # -- the lists' log (the fetcher stand-in's events) --
    def make_log(self):
        if self.log_path.exists():
            return
        if not self.binary:
            raise RuntimeError('the oracle needs --oracle-service (tensor-oracle-svc)')
        d = self.d
        out = subprocess.run([str(self.binary), 'make-log', str(self.log_path) + '.tmp', '--product', d['product'],
                              '--market', str(d['market']), '--t0', str(d['t0']), '--expiry', str(d['expiry']),
                              '--terms', ','.join(map(str, d['terms'])), '--scenario', d.get('scenario', 'oracle'),
                              '--seed', str(d.get('seed', 7)), '--level', str(d.get('level', 500_000)),
                              '--base', str(d.get('base', DEFAULT_BASE))]
                             # TEST ONLY (a stand-in definition): accounts 1..N with oracle cash and AMBA for users' calls.
                             + (['--test-users', d['test_users']] if d.get('test_users') else []),
                             capture_output=True, text=True, check=True)
        (self.mdir / 'lists-log.json').write_text(out.stdout.strip())
        os.replace(str(self.log_path) + '.tmp', self.log_path)

    # -- the chain's term: note accounts, then the services --
    def on_term_open(self, term):
        threading.Thread(target=self._open, args=(term,), name=f'oracle-{self.c.symbol}', daemon=True).start()

    def _open(self, term):
        """The note accounts, then the services. A request that got no committed reply in its tries (a busy chain, a
        lost reply) is tried again while this term is the chain's open one (the steps are the restart's: whatever
        committed is found again), so one slow moment does not leave the market without its oracle (and its index)
        until a restart. Anything else stops here, as before."""
        while True:
            try:
                self.make_log()
                accounts = self.note_accounts(term)
                self.start(term, accounts)
                return
            except Exception as error:  # noqa: BLE001 - surfaced in /v1/l1/oracle and the log; the market goes on
                if self.c.term is not term or not term.open:
                    # The term ended while its note accounts were being made (shared USDC's activation term rolls
                    # over at once): the next term's open makes them again; nothing to report.
                    self.log('oracle-open-superseded', term=getattr(term, 'number', None), error=repr(error)[:160])
                    return
                again = isinstance(error, RuntimeError) and 'no committed reply' in str(error) and not self.stopping \
                    and not self.c.hub.stop.is_set() and self.c.term is term and term.open
                if not again:
                    self.errors.append(repr(error)[:300])
                    self.log('oracle-error', error=repr(error)[:300])
                    return
                self.log('oracle-open-retry', error=repr(error)[:300])
                time.sleep(REPLY_WAIT_S)

    def free_slot(self, term, taken):
        a = term.market.authority
        hub = self.c.hub
        start = a.keyless_from if a.keyless_from is not None else None
        if start is None:
            raise RuntimeError('the oracle\'s note accounts open on the chain: run the chain with --open-from')
        with hub.lock:
            claimed = set(hub.accounts.values()) | set(hub.opened) | self.c.open_refused | set(taken)
            if hub.bridge:
                claimed |= {int(x) for x in hub.bridge.state['accounts']}
        return next(s for s in range(start, len(term.market.book.rows)) if s not in claimed and not a.keyed(s))

    def note_accounts(self, term):
        """Each validator's note account on this chain: opened with its root (KEY, KEY, OPEN), its note session granted
        (GRANT at the next root nonce); carried by the chain across terms, so a later term finds them and does nothing."""
        import service as S        # noqa: PLC0415 (the request builders; imported late: service imports this module)
        import fixture as F        # noqa: PLC0415
        path = self.mdir / 'accounts.json'
        have = json.loads(path.read_text()) if path.exists() else {}
        out = {}
        for v in range(4):
            key, public = self.note_key(v)
            sk, pk = self.root_key(v)
            entry = have.get(str(v))
            a = term.market.authority
            account = entry['account'] if entry else None
            lost = []
            for _ in range(16):
                if account is None:
                    account = self.free_slot(term, [e['account'] for e in out.values()] + lost)
                if a.keyed(account):
                    if self.c.opened_key(account) == pk:
                        break
                    lost.append(account)          # another key's slot (someone opened it first)
                    account = None
                    continue
                # The free-slot hint is a hint (a client may open the same slot first): the chain decides. An OPEN
                # refused for a slot someone else took moves on to the next free slot.
                for part in S.key_parts(self.c.market_id, term.chain, account, pk):
                    self.submit_one(None, part, 'oracle-key')
                signed = S.open_signed(self.c.market_id, term.chain, account, pk)
                with self.c.falcon_lock:
                    signature = self.falcon_factory().sign(sk, signed)
                try:
                    try:
                        self.submit_one(account, F.finish(signed, signature), 'oracle-open')
                    except Refused as refused:
                        if refused.admission != S.UNFUNDED:
                            raise
                        # A keyless slot opens only once an opening deposit funded it for its key (auth.cuh
                        # open_funded): fund it, then OPEN again.
                        self.fund_note_slot(term, account, pk)
                        with self.c.falcon_lock:
                            signature = self.falcon_factory().sign(sk, signed)
                        self.submit_one(account, F.finish(signed, signature), 'oracle-open')
                    break
                except Refused as refused:
                    if refused.admission not in (S.ACCOUNT_TAKEN, S.KEY_INCOMPLETE) or entry:
                        raise
                    lost.append(account)
                    account = None
            if account is None or self.c.opened_key(account) != pk:
                raise RuntimeError(f'validator {v}: no note account opened')
            session = next((s['id'] for s in a.sessions if s['account'] == account and s['active']
                            and s['key'] == public.hex()), None)
            if session is None:
                nonce = a.cursor(account)[0]
                signed = S.grant_signed(self.c.market_id, term.chain, account, nonce, public)
                with self.c.falcon_lock:
                    signature = self.falcon_factory().sign(sk, signed)
                self.submit_one(account, F.finish(signed, signature), 'oracle-grant')
                session = nonce
            found = next((s for s in a.sessions if s['account'] == account and s['id'] == session), None)
            if found is None or found['key'] != public.hex():
                raise RuntimeError(f'validator {v}: its note session on account {account} did not commit')
            out[str(v)] = dict(account=account, session=session, public=public.hex(), top=found['top'])
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps({v: {k: e[k] for k in ('account', 'session', 'public')} for v, e in out.items()}))
        tmp.replace(path)
        return out

    def fund_note_slot(self, term, account, public):
        """Wait until an opening deposit funded keyless slot `account` for the note root `public` (the slot's row above
        0, its funding tag the key's: auth.cuh open_funded). On a TEST fake Solana (bridge.FakeSolana, the validators'
        bridge) the gateway makes that deposit itself (1 atom of USDC from a test wallet, as the admin fake-deposit
        route does); on a real cluster someone sends it (the deposit transaction with `root`, docs/release bridge.md),
        and this logs the slot and the key once and waits. Only a fresh chain gets here: a carried chain's note
        accounts are keyed already."""
        import service as S        # noqa: PLC0415
        hub, bridge = self.c.hub, self.c.hub.bridge
        named = hashlib.sha256(public).digest()
        tag = S.BV.funding_tag(named)
        a = term.market.authority
        if a.funded_for(account) != tag:
            if bridge is not None and getattr(bridge, 'mode', None) == 'validators' and \
                    isinstance(bridge.source, S.B.FakeSolana):
                with hub.lock:
                    bridge.touch(account)      # the validators' observers watch the slot
                    bridge.save()
                wallet = f'fake-wallet-oracle-note-{self.c.symbol}-{account}'
                bridge.source.fund('USDC', wallet, 1)
                bridge.source.deposit('USDC', wallet, S.BV.recipient(term.chain, public), 1)
                self.log('oracle-note-deposit', account=account, root=named.hex(), test=True)
            else:
                self.log('oracle-note-needs-deposit', account=account, root=named.hex())
        while not (a.funded_for(account) == tag and term.market.book.rows[account][3] > 0):
            if self.stopping or hub.stop.is_set() or self.c.term is not term or not term.open:
                raise RuntimeError('stopping')
            time.sleep(0.2)

    def submit_one(self, account, request, what, tries=20):
        """One request, sent again (the same bytes: the chain answers a repeat from its results ring) until committed."""
        for _ in range(tries):
            if self.stopping:
                raise RuntimeError('stopping')
            pend = self.c._submit(account, request, what, REPLY_WAIT_S)
            # A held row dropped unanswered (Chain.drop_held: no certificate or proof in 30 s) is not committed for us:
            # sent again, the chain answers the repeat from its results ring and the row is released with its proof.
            if pend.reply is not None and pend.done.is_set() and not pend.dropped:
                if pend.reply['admission'] not in (0, 1):     # APPLIED, RETRY
                    raise Refused(what, pend.reply['admission'])
                return pend
            time.sleep(0.2)
        raise NoReply(f'{what}: no committed reply')

    def weights(self, term):
        w = term.cert_weights or [int(x) for x in (self.c.args.weights or '1,2,3,4').split(',')]
        total = sum(w)
        return w, total - (total - 1) // 3      # committee.cuh configure: the card's quorum

    def start(self, term, accounts):
        """The four services for this chain (again only when the chain changed: a new chain is a new feed)."""
        chain_hex = term.chain.hex()
        weights, quorum = self.weights(term)
        remote = self.placement()
        with self.lock:
            if self.chain_hex == chain_hex and all(p.poll() is None for p in self.procs.values()):
                self.ready.set()
                return
            self.stop_services()
            kill_leftovers(self.mdir / 'pids.json', self.dir)
            self.chain_hex = chain_hex
            cdir = self.cdir()
            cdir.mkdir(parents=True, exist_ok=True)
            self.notes = {(e['account'], e['session']): int(v) for v, e in accounts.items()}
            conf = [f'chain {chain_hex}', f'market {self.c.market_id}', f'quorum {quorum}',
                    f'import_weight {sum(weights)}', f'tolerance_ms {self.d.get("tolerance_ms", TOLERANCE_MS)}',
                    f'log {self.rel(self.log_path)}']
            conf += [f"note {e['account']}:{e['session']}:{weights[int(v)]}:{e['public']}"
                     for v, e in sorted(accounts.items(), key=lambda kv: int(kv[0]))]
            (cdir / 'pipe.conf').write_text('\n'.join(conf) + '\n')
            self.feed = (cdir / 'feed.bin').open('ab', buffering=0)
            self.feed_positions = self.last_feed_position(cdir / 'feed.bin')
            stores = [cdir / f'v{v}' for v in range(4)]
            rel = self.rel
            for v in range(4):
                (stores[v] / 'outbox').mkdir(parents=True, exist_ok=True)
                command = [str(self.binary), 'run', '--me', str(v), '--conf', rel(cdir / 'pipe.conf'),
                           '--dir', rel(stores[v]), '--ring', rel(self.ring(v)), '--feed', rel(cdir / 'feed.bin'),
                           '--outbox', rel(stores[v] / 'outbox'), '--peers', ','.join(map(rel, stores)),
                           '--note-secret', rel(self.vdir(v) / 'note.seed'), '--clock', self.d.get('clock', 'host'),
                           '--first-nonce', str(accounts[str(v)]['top']), '--status', rel(stores[v] / 'status.json')]
                if v == 0:
                    command.append('--leader')
                (cdir / 'calls').mkdir(exist_ok=True)
                command += ['--calls', rel(cdir / 'calls')]
                if self.live:
                    command += ['--inbox', rel(self.inbox)]
                if self.prices:
                    command += ['--price-rows']
                    if self.price_max_age is not None:
                        command += ['--price-max-age', str(int(self.price_max_age))]
                if v in remote:     # beside its validator, on its host (the same binary path there)
                    self.procs[v] = self.remote().start(f'oracle-m{self.c.market_id}-v{v}', remote[v], command,
                                                        cwd='{oracle}', mirrors=[self.mirror(cdir, v)],
                                                        log='{oracle}/' + rel(stores[v] / 'service.log'))
                    continue
                log = (stores[v] / 'service.log').open('a')
                self.procs[v] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=self.dir,
                                                 start_new_session=True)
            (self.mdir / 'pids.json').write_text(json.dumps([p.pid for p in self.procs.values()
                                                             if isinstance(p, subprocess.Popen)]))
            self.log('oracle-services', chain=chain_hex[:16], quorum=quorum, weights=weights,
                     accounts={v: e['account'] for v, e in accounts.items()}, expiry=self.d['expiry'],
                     clock=self.d.get('clock', 'host'), hosts={v: h for v, h in remote.items()} or None)
            if not self.pumps:
                self.pumps = [threading.Thread(target=self.pump, args=(v,), name=f'oracle-pump-{self.c.symbol}-{v}',
                                               daemon=True) for v in range(4)]
                for t in self.pumps:
                    t.start()
            self.ready.set()

    @staticmethod
    def last_feed_position(path):
        data = path.read_bytes() if path.exists() else b''
        at, last = 0, 0
        while at + 12 <= len(data):
            last, n = struct.unpack_from('<QI', data, at)
            at += 12 + n
        return last

    def stop_services(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        self.procs = {}
        if self.feed:
            self.feed.close()
            self.feed = None

    def stop(self):
        self.stopping = True
        with self.lock:
            self.stop_services()

    # -- the outboxes --
    def pump(self, v):
        """Validator v's outbox: its notes in batch order, each piece committed before the next (a note counts only
        with its pieces in order), then the leader's imports. Each file once (sent.txt)."""
        while not self.stopping and not self.c.hub.stop.is_set():
            try:
                with self.lock:
                    chain_hex = self.chain_hex
                term = self.c.term
                if chain_hex is None or term is None or not term.open or term.chain.hex() != chain_hex:
                    time.sleep(0.1)
                    continue
                box = self.cdir(chain_hex) / f'v{v}' / 'outbox'
                sent_path = box.parent / 'sent.txt'
                sent = set(sent_path.read_text().split()) if sent_path.exists() else set()
                names = sorted(p.name for p in box.glob('*.bin') if p.name not in sent)
                notes = [n for n in names if n.startswith('notes-')]
                imports = [n for n in names if n.startswith('import-')]
                hold = os.environ.get('L1SVC_TEST_ORACLE_HOLD_SETTLE')
                if hold and os.path.exists(hold):
                    # TEST only (test_oracle.sh ORACLE_TEST_ROLLOVER_CLOSED=1): the settle import (op 4) is not sent
                    # while this file exists, so a rollover can fall between the close and the settle.
                    imports = [n for n in imports if not n.startswith(f'import-{OP_SETTLE}-')]
                    if not notes and not imports:
                        time.sleep(0.1)
                        continue
                for name in notes + imports:
                    price = name.startswith(f'import-{PRICE_OP}-')
                    for request in self.unframed((box / name).read_bytes()):
                        what = 'oracle-note' if name.startswith('notes-') else 'oracle-import'
                        account = struct.unpack_from('<I', request, 72)[0] if what == 'oracle-note' else None
                        try:
                            self.submit_one(account, request, what, tries=PRICE_TRIES if price else 1_000_000)
                        except Refused as refused:
                            if refused.admission == ALREADY_EXECUTED:
                                # These exact bytes already executed: the reply was lost at a term's end (shared
                                # USDC's activation term rolls over right after it opens). The chain has them; sending
                                # them again would be refused for ever and hold every later note of this validator.
                                self.log('oracle-already-executed', validator=v, file=name, what=what)
                                continue
                            # An oracle price (op 5) the chain refuses (a card's ring without the row, or a bundle
                            # without the mark) is passed over: the next print brings a newer one. Close and settle
                            # are sent until they commit, as before.
                            if not price:
                                raise
                            self.log('oracle-price-refused', validator=v, file=name, admission=refused.admission)
                        except NoReply:
                            # A price no reply ever came for (the leader dropped it: its ring lacks the row): passed
                            # over the same way (PRICE_TRIES), so the notes and prices after it go on.
                            if not price:
                                raise
                            self.log('oracle-price-unanswered', validator=v, file=name, tries=PRICE_TRIES)
                    with sent_path.open('a') as f:
                        f.write(name + '\n')
                    self.log('oracle-sent', validator=v, file=name)
                if not names:
                    time.sleep(0.02)
            except Exception as error:  # noqa: BLE001 - logged; the pump goes on
                if self.stopping:
                    return                                   # the gateway stops: not an error
                self.errors.append(repr(error)[:300])
                self.log('oracle-pump-error', validator=v, error=repr(error)[:300])
                time.sleep(0.5)

    @staticmethod
    def unframed(data):
        out, at = [], 0
        while at + 4 <= len(data):
            n = struct.unpack_from('<I', data, at)[0]
            out.append(data[at + 4:at + 4 + n])
            at += 4 + n
        return out

    # -- the committed stream (Chain.commit, hub lock held, in position order) --
    def committed(self, position, request, outcome):
        kind = struct.unpack_from('<I', request, 64)[0]
        if kind == IMPORT_KIND:
            # A close, a settle or an oracle payout (a credit import is the pool's).
            ours = (import_row(request) or (0, 0))[1] in (OP_CLOSE, OP_SETTLE, OP_ORACLE_OUT)
            # The oracle price (op 5) the leader's service sent (--oracle-mark): the services count it imported.
            ours = ours or (self.prices and len(request) == IMPORT_BYTES and request[HEADER_BYTES + 1] == PRICE_OP
                            and struct.unpack_from('<I', request, 68)[0] == self.c.market_id)
        elif kind == CASH_KIND:
            # An account's own collateral into the oracle that applied (docs/oracle.md): the services
            # credit its oracle cash, backed by this request at this position.
            ours = request[HEADER_BYTES + 1] == OP_ORACLE_IN and (outcome or {}).get('status') == 0
        elif kind == TRADE:
            account = struct.unpack_from('<I', request, 72)[0]
            session = struct.unpack_from('<Q', request, 88)[0]
            # A validator's note, or a piece of a user's call note: every request here is one the chain applied, so a
            # piece's signature, session and nonce were checked by the cards (the services count only these).
            ours = (account, session) in self.notes or call_piece(request) is not None
        else:
            ours = False
        if not ours or self.feed is None or position <= self.feed_positions:
            return
        self.feed.write(struct.pack('<QI', position, len(request)) + request)
        self.feed_positions = position
        if kind == IMPORT_KIND:
            self.log('oracle-import-committed', position=position, row=import_row(request), outcome=outcome)

    # -- the reporter's inbox (LIVE) --
    def feed_value(self, value, ts=None, seq=None):
        """The reporter's newest value for this market's product (a whole number at the source's scale, or None: a
        heartbeat) and the source's own time of it (unix seconds, or None), into the inbox the leader's service reads
        (replaced whole; `seq` grows: the wall clock in ms)."""
        if not self.live:
            raise RuntimeError(f'{self.c.symbol}: the oracle is not live (service.py --oracle-feed)')
        seq = int(seq if seq is not None else time.time() * 1000)
        text = f'seq {seq}\n' + (f'{self.d["product"]} {int(value)} {int(ts or 0)}\n' if value else '')
        tmp = self.inbox.with_name(f'.inbox.{os.getpid()}.{threading.get_ident()}.tmp')
        tmp.write_text(text)
        os.replace(tmp, self.inbox)
        return seq

    # -- views --
    def services(self):
        out = []
        if self.chain_hex is None:
            return out
        for v in range(4):
            path = self.cdir() / f'v{v}' / 'status.json'
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                out.append(None)
        return out

    # -- users' own calls (tensor/model/src/user.rs) --
    def encode(self, body):
        """A user's request from its JSON (the services' binary: tensor_model::user_json), on this chain and market:
        {request: hex, digest: hex, says}, or an error. The bytes are what the user's session signs the digest of."""
        if self.binary is None or self.chain_hex is None:
            return 503, {"error": "the oracle services are not running on this chain yet"}
        account = body.get('account')
        if isinstance(account, str) and account.startswith('l1-account-'):
            account = int(account[len('l1-account-'):])
        req = {k: body[k] for k in ('call', 'stake') if k in body}
        req.update(chain=self.chain_hex, market=self.c.market_id, account=account)
        out = subprocess.run([str(self.binary), 'encode'], input=json.dumps(req), capture_output=True, text=True,
                             timeout=10)
        try:
            reply = json.loads(out.stdout)
        except ValueError:
            return 500, {"error": (out.stderr or 'the encoder said nothing').strip()[-300:]}
        return (400 if 'error' in reply else 200), dict(reply, chain=self.chain_hex, market=self.c.key)

    def submit_call(self, body, finish):
        """POST /v1/l1/oracle/calls {market, request: hex, pieces: [hex x4]}: the request's bytes are kept by digest
        for the services; the four call note pieces (cancels at CALL_PRICE + i carrying the digest, signed by the
        user's session) go to the chain in order. Every piece must commit; the reply names their positions. The
        gateway signs nothing and cannot change the call: the services take only bytes whose digest the note carries,
        from the account that sent it."""
        with self.lock:
            chain_hex = self.chain_hex
        if chain_hex is None:
            return 503, {"error": "the oracle services are not running on this chain yet"}
        request = bytes.fromhex(str(body.get('request', '')))
        pieces = [bytes.fromhex(str(x)) for x in body.get('pieces') or ()]
        if not request or len(request) > MAX_CALL_BYTES:
            return 400, {"error": f"request: 1 to {MAX_CALL_BYTES} bytes"}
        if request[0] != 1 or request[1:33] != bytes.fromhex(chain_hex) \
                or struct.unpack_from('<I', request, 33)[0] != self.c.market_id:
            return 400, {"error": "the request is not of this version, chain and market"}
        account = struct.unpack_from('<I', request, 37)[0]
        digest = call_digest(request)
        if len(pieces) != CALL_PIECES:
            return 400, {"error": f"pieces: the {CALL_PIECES} call note requests"}
        sessions = set()
        for i, piece in enumerate(pieces):
            got = call_piece(piece)
            if got is None or got[0] != i or got[1] != digest[8 * i:8 * i + 8]:
                return 400, {"error": f"piece {i} is not the call note's (cancel at price {CALL_PRICE + i}, qty 0, "
                                      f"target = digest bytes {8 * i}..{8 * i + 8})"}
            g, kind, market, who = piece[32:64], *struct.unpack_from('<III', piece, 64)
            if g != bytes.fromhex(chain_hex) or market != self.c.market_id or who != account:
                return 400, {"error": f"piece {i}: another chain, market or account than the request's"}
            sessions.add(struct.unpack_from('<Q', piece, 88)[0])
        if len(sessions) != 1:
            return 400, {"error": "the pieces come from one session"}
        calls = self.cdir(chain_hex) / 'calls'
        calls.mkdir(parents=True, exist_ok=True)
        path = calls / digest.hex()
        if not path.exists():
            tmp = path.with_name(f'.{digest.hex()}.{os.getpid()}.{threading.get_ident()}.tmp')
            tmp.write_bytes(request)
            os.replace(tmp, path)
        positions = []
        for i, piece in enumerate(pieces):
            pend = self.c._submit(account, piece, 'oracle-call', REPLY_WAIT_S * 4)
            status, out = finish(pend)
            if status != 200:
                return status, dict(out, digest=digest.hex(), piece=i, committed=positions)
            positions.append(out.get('position'))
        self.log('oracle-user-call', account=account, digest=digest.hex()[:16], position=positions[-1])
        return 200, {"market": self.c.key, "account": account, "digest": digest.hex(), "positions": positions,
                     "position": positions[-1], "then": "GET /v1/l1/oracle/calls?market=&account= for its result"}

    def user_view(self, account=None):
        """Users' calls, the product's heads and claims and the users' cash and stake, as the leader's service has them
        (its status `users`), optionally for one account."""
        services = self.services()
        lead = services[0] if services else None
        users = (lead or {}).get('users') or {}
        if account is not None:
            users = dict(users, calls=[x for x in users.get('calls', []) if x.get('account') == account],
                         accounts={k: v for k, v in (users.get('accounts') or {}).items() if k == str(account)})
        return dict(users, market=self.c.key, chain=self.chain_hex, oracleTime=(lead or {}).get('oracleTime'),
                    agreed=len({s['fingerprint'] for s in services if s}) <= 1 and all(services) if services else None)

    def view(self):
        services = self.services()
        lead = services[0] if services else None
        fingerprints = {s['fingerprint'] for s in services if s}
        return dict(definition={k: v for k, v in self.d.items() if k != 'note'}, chain=self.chain_hex,
                    services=services, agreed=len(fingerprints) <= 1 and all(services) if services else None,
                    liveValue=lead.get('liveValue') if lead else None, period=lead.get('period') if lead else None,
                    liveTick=index_tick(self.d['terms'], lead.get('liveValue')) if lead else None,
                    scenario=self.d.get('scenario', 'oracle'), feed=lead.get('feed') if lead else None,
                    oracleTime=lead.get('oracleTime') if lead else None, rows=lead.get('rows') if lead else [],
                    imports=lead.get('imports') if lead else [], feedPosition=self.feed_positions,
                    running={v: p.poll() is None for v, p in self.procs.items()}, errors=self.errors[-5:])


def index_tick(terms, value):
    """The oracle value as the card's tick (settle/chain.cuh oracle_tick): floor((value - lo) / value_per_tick) held
    to [0, 1023], 0 at or below lo. None for no value."""
    if value is None:
        return None
    lo, vpt = terms[0], terms[1]
    return 0 if value <= lo else min((value - lo) // vpt, GRID_TOP)


VALUE_DECIMALS = 6           # the oracle's values: 100.000000 is 100,000,000


def decimal_text(d):
    """A Decimal as the views write values: no exponent, no trailing zeros ("100", "100.2", "-0.4", "0")."""
    if d == 0:
        return '0'
    text = format(d, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


class Scale:
    """A market's values on the site's scale (the /v1 views; web/src/lib/futures/market.ts futuresGrid), from its terms
    [lo value, value per tick, k] (the chain's manifest): tick p shows as the index value p x step (`stepValue`), a
    premium is k cash units (USDC atoms) a lot a tick (`k`), so a point is k / step atoms a lot (`lotUsdPerPoint`). The
    orders the chain takes stay in ticks (0..1023).

    Terms whose grid starts at 0 (genesis.TERMS: [0, 200000, 2000]) show the oracle's own points: step = value per tick
    at 6 decimals (0.2), so tick 500 is 100 and a point is $0.01 a lot, as on the Solana site. Terms with another lo
    (the [700000, 1000, 2000] chains opened before 7 December carry) show their ticks (step 1, the index (value - lo) /
    value per tick), as the views did before: the site's scale has no offset (posToValue = position x step)."""

    def __init__(self, terms):
        self.terms = tuple(int(t) for t in terms)
        self.lo, self.vpt, self.k = self.terms
        self.points_scale = self.lo == 0
        self.step = Decimal(self.vpt).scaleb(-VALUE_DECIMALS) if self.points_scale else Decimal(1)
        self.decimals = VALUE_DECIMALS if self.points_scale else 0

    def value(self, tick):
        """Tick `tick` as an index value (text)."""
        return decimal_text(Decimal(tick) * self.step)

    def number(self, tick):
        """Tick `tick` as an index value (a number: the candles')."""
        return float(Decimal(tick) * self.step)

    def tick(self, value):
        """An index value (text, from these views) as the nearest tick."""
        return int((Decimal(str(value)) / self.step).to_integral_value())

    def index(self, value):
        """An oracle value (6 decimals) on this scale, exactly to 6 decimals of a point (text); None for none."""
        if value is None:
            return None
        q = (Decimal(value) - Decimal(self.lo)) / Decimal(self.vpt) * self.step
        return decimal_text(q.quantize(Decimal(1).scaleb(-6)))

    def usd_per_point(self):
        """USDC a lot one index point is worth (k / step atoms): "0.01" at [0, 200000, 2000]."""
        return decimal_text(Decimal(self.k) / self.step / Decimal(10 ** 6))


GRID_TOP = 1023


def market_fields(c):
    """The /v1 fields a market's view takes from its definition, its chain's settlement record and its oracle; values on
    the market's scale (c.scale: Scale of the chain's terms)."""
    oracle = getattr(c, 'oracle', None)
    term = c.term
    scale = c.scale
    settlement = term.market.settlement if term else None
    phase = (settlement or {}).get('phase', 0)
    expiry = oracle.d['expiry'] if oracle else None
    view = oracle.view() if oracle else {}
    period = view.get('period') or {}
    live = view.get('liveValue')
    return dict(expiryTs=expiry, phase=PHASES[phase], settlement=settlement,
                # The settled value on the scale (100.123456 at [0, 200000, 2000]); the record's own is in `settlement`.
                settlementValue=scale.index(settlement['value']) if phase == 2 else None,
                settlementSource=('oracle' if settlement['source'] == 0 else 'stakers fallback') if phase == 2 else None,
                periodStatus=period.get('status') or ('settled' if phase == 2 else 'live' if oracle else None),
                liveValue=live, valueDecimals=period.get('valueDecimals', 0),
                listingTs=period.get('effectiveListingTs') or None,
                liveTick=view.get('liveTick'),
                # The index (the contract's live value) on the scale, at the oracle's clock (the Solana views' shape).
                index=dict(value=scale.index(live), ts=view.get('oracleTime') or int(time.time()))
                if oracle and live is not None else None,
                indexValue=scale.index(live) if oracle else None,
                # The listing's reference: the board's base on the scale ("100" at [0, 200000, 2000]).
                referenceValue=scale.index(oracle.d.get('base', DEFAULT_BASE)) if oracle else None,
                oracleIndex=dict(value=str(view['liveValue']), valueDecimals=period.get('valueDecimals', 0),
                                 tick=view.get('liveTick'), terms=list(oracle.d['terms']),
                                 oracleTime=view.get('oracleTime'), scenario=view.get('scenario'),
                                 feed=view.get('feed')) if oracle and view.get('liveValue') is not None else None)


def config_programs(hub):
    """/v1/config programs.oracle: the oracle's identity on the L1: the hash of the markets' definitions (the lists'
    genesis inputs), or None when no oracle runs."""
    path = getattr(hub, 'oracle_dir', None)
    if not path or not (Path(path) / 'markets.json').exists():
        return None
    return 'l1-lists:' + hashlib.sha256((Path(path) / 'markets.json').read_bytes()).hexdigest()[:32]
