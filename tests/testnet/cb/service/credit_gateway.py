"""Staked AMBA backs the house maker, on the service gateway (docs/markets.md: the wiring).

The pool's rules are the CPU rulebook's (tensor/model credit.rs, B), run by one `tensor-credit-svc` per validator; the
cards hold each market's credit line and check every credit import against their own ring (A). This module is the
transport between them, and the pool's TEST sequencer:

- the pool log (`DIR/pool.log`, section 4.1): one event a line, `<pos> <time_s> <kind> key=value ...`, appended whole
  (one write with its newline, synced), positions from 1, the gateway's Unix time never decreasing, never rewritten.
  Line 1 is the genesis: section 0's parameters and every market with its expiry from the oracle's definitions
  (oracle_gateway.definitions), written once. Then the routes' events (stake, start_unstake, cancel_unstake, unstake;
  TEST: price, test_amba) and the chain's committed outcomes the pool reads (lent, settled, exit). The log is ordered
  by this gateway alone: a labelled stand-in for list batches accepted by notes at quorum weight (the spec's
  "Ordering, honestly"); every service replays the same log on its own and every card checks the imports against its
  own service's rows, so a gateway that fed validators different logs gets its imports refused, not forged;
- the services: per market chain, one per validator (each market's four validators run their own pipeline here), each
  replaying the whole log into its ring file `DIR/m{market}/ring-{v}.bin` (rows of every market; the card looks up its
  own market's), which that validator's driver posts into the card's import ring (TC_TERM_CREDIT_RING, '{role}' its
  role, beside the oracle's ring; pinned/bundle/driver/oracle_ring.py) and acknowledges in `PATH.posted`; its status
  in `DIR/m{market}/v{v}/status.json`. With validators on separate hosts (service.py --roster; multihost.py's
  `credit` side file and host services), validator v's service runs on v's host, started by its agent through the hub,
  in the host's `{oracle}/credit` folder, the same relative layout: the pool log goes down as a replica (append-only),
  its status and its ring's `.posted` come up whole and its ring file comes up as a tail, so the gateway's checks
  below read every validator's files here as on one host; the ring file itself is written beside its driver, at the
  path the launcher gives it (`{oracle}/credit/m{market}/ring-{v}.bin`);
- the imports: a market's credit import (kind 7, op 7: n = the pool's line number for the market, value at body offset
  40 = the target line, source 0) is submitted only once every validator's `PATH.posted` covers that same row
  (import weight = all), the newest line first (a newer line supersedes an older one not yet imported), as the oracle's
  imports are; nothing for a Final market (the card refuses it there);
- the outcomes: every committed credit import (lent = its notional L'), settle import (settled d = D from the outcome,
  r = R from the gateway's replay, which checks D against the chain's) and withdraw that pays a recovery x after a
  short settlement (exit, the account's id) the gateway's replay applies, whichever route brought it (the relay, the
  bridge, a raw submission), is appended at its chain position (Chain.commit: in position order). Not other clients'
  (open clients, prod-line decision 4): the leader answers each request at its sender only, so this gateway never
  receives their bytes or reply rows and its replay passes their positions (Chain.commit, Market.skip_to); a creditor
  that withdraws through another client gets no exit line until the services read their own validator's archive;
- the bridge's 1:1 checks (bridge.py) leave out what no vault backs (off_vault: the line, a shortfall's AMBA part);
- AMBA from the bridge's AMBA vault (docs/bridge.md): the carryover reader's
  `carryover` lines (carryover.py: the staked part of the carryover claims), `bridgeAmba` (an account's bridge AMBA
  cash into its free AMBA: a `bridge_amba` line of its moved-in total; the bridge's AMBA cash drops by it at once) and
  `withdrawAmba` (free AMBA back to the account's bridge AMBA cash, a `withdraw_amba` line; checked against the lead
  service's state first, so the line applies; back in the cash once applied, and withdrawn from there to
  `destination` by the bridge if it names one: carryover.Carryover).
- AMBA to a market chain's staking list and back (the oracle's AMBA: it backs oracle sources, docs/oracle.md):
  `oracleIn` (root-signed like every stake route, naming the market and its oracle's chain: an `oracle_in` line; the
  pool debits the free AMBA, and every validator's oracle service of that chain replays this log itself and credits
  the account's staking-list AMBA for each applied line, tensor-oracle-svc --pool-log) and, back, the account's own
  `ToPool` call on the chain (a call note, oracle_user.py): once every validator's oracle service shows the same
  payout (account, amount, its running total n) this gateway appends its `oracle_out` line (oracle_pump), in n order,
  for the account's id; the pool refuses one that is not the next total or passes what it sent that chain's list.
  Carryover stake reaches a list only through the pool's own unstake (its timer) to free AMBA.

Ids are an account's root key hash as the bridge names it (bridge.recipient: sha256 of its domain and the Falcon root
public key), the same on every market chain. Without legacy signing (production) a stake route needs the account's
root signature over STAKE_DOMAIN, its id, the action, the amount and the id's count of signed events so far (GET
/v1/stake?account= gives it), so a signature is good once; with legacy signing (TEST) the gateway acts for the account.
Not here (the spec's list): the pool's log on notes at quorum, the bridge's AMBA into the pool, the production price
source (the chain's own AMBA market), each service reading its own validator's archive instead of this gateway's
outcomes (other clients' withdrawals the gateway never sees are not in the log; see the outcomes above).
"""
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import threading
import time

import oracle_gateway as OG
import bridge as B  # this folder: the bridge; its state files' load_state and save_json

# Section 0, the Solana program's utilization: the genesis parameters. A TEST pool (--credit-test)
# takes test prices and test AMBA and lends from its first price (first_hour 0).
GENESIS = dict(rate_bps=10_000, twap_secs=3_600, max_price_age=3_600, first_hour=1, expiry_window=86_400,
               unbond_secs=604_800, test_price=0)
ROW_BYTES, ROW_BYTES_NODE_TIME = 64, 80        # model/src/service.rs Row (80 under TC_NODE_TIME)
CASH, OP_WITHDRAW, OP_TRANSFER_OUT = 9, 9, 12
# The route's actions and the log's kinds (section 4.1), and the code each signs as.
ACTIONS = {'stake': ('stake', 1), 'startUnstake': ('start_unstake', 2), 'cancelUnstake': ('cancel_unstake', 3),
           'unstake': ('unstake', 4), 'withdrawAmba': ('withdraw_amba', 5), 'bridgeAmba': ('bridge_amba', 6),
           'oracleIn': ('oracle_in', 7)}
SIGNED_KINDS = ('stake', 'start_unstake', 'cancel_unstake', 'unstake', 'withdraw_amba', 'bridge_amba', 'oracle_in')
STAKE_DOMAIN = b'amoeba/l1-stake/v1'.ljust(32, b'\0')
U64_MAX = (1 << 64) - 1
NO_OWNER = 0xFFFFFFFF
SUBMIT_WAIT_S = 3.0          # one import's reply wait before it is sent again (oracle_gateway.REPLY_WAIT_S)
STATUS_WAIT_S = 3.0          # a route's wait for the lead service to read its line (the reply only; the line stays)


def credit_import(chain_id, market, n, value):
    """The credit import request (settle/chain.cuh import_request's form, op 7; model/src/pipe.rs import_request)."""
    out = bytearray(OG.IMPORT_BYTES)
    out[:21] = b'amoeba/tensor/auth/v1'
    out[32:64] = chain_id
    struct.pack_into('<IIIIQQII', out, 64, OG.IMPORT_KIND, market, 0, 0, 0, 0, 64, 0)
    body = OG.HEADER_BYTES
    out[body + 1] = OG.OP_CREDIT
    struct.pack_into('<I', out, body + 4, market)
    struct.pack_into('<QQ', out, body + 32, n, value)
    return bytes(out)


def stake_message(who, action, amount, seq, destination=None, market=None, chain=None):
    """What an account's root signs for a stake route (without legacy signing): the domain, its id (32 bytes), the
    action's code, the amount (shares for start_unstake; u64 max = all; for bridgeAmba the AMBA moved, not the total),
    and its count of signed events so far; for withdrawAmba then its destination (32 bytes: a Solana token account the
    bridge pays it to; all zero: it stays in the account's bridge AMBA cash); for oracleIn then the market (u32) and
    its oracle's chain (32 bytes: GET /v1/l1/oracle?market= `chain`), whose staking list the AMBA goes to."""
    out = STAKE_DOMAIN + bytes.fromhex(who) + struct.pack('<BQQ', ACTIONS[action][1], amount, seq)
    if action == 'withdrawAmba':
        import bridge as B
        out += B.address(destination)
    if action == 'oracleIn':
        out += struct.pack('<I', market) + bytes.fromhex(chain)
    return out


def parse_line(text):
    """(pos, time, kind, {key: value}) of a log line (the writer's own form)."""
    pos, t, kind, *rest = text.split(' ')
    return int(pos), int(t), kind, dict(item.split('=', 1) for item in rest)


class PoolLog:
    """The pool log's writer (section 4.1). One writer, under its lock; the file is opened for append for each line."""

    def __init__(self, path, clock=time.time):
        self.clock = clock
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pos, self.time, self.genesis = 0, 0, None
        self.outcomes = set()         # (market, kind, chain position) already appended
        self.recovered = {}           # market -> the recoveries x its exit lines paid (the AMBA part already paid)
        self.signed = {}              # id -> its signed events so far (the stake routes' sequence)
        self.exits = {}               # recipient (hex) -> the AMBA withdraw_amba lines named it (pool_exits.py)
        self.carried = {}             # id -> the highest carryover total appended
        self.bridged = {}             # id -> the highest bridge_amba total appended (the bridge's moved-to-pool)
        self.deposited = {}           # id -> the highest deposit_amba total appended (Solana deposits to its pool id)
        self.oracle_out = {}          # (market, chain hex) -> the highest oracle_out total n appended
        self.markets = {}             # market -> expiry: the genesis's markets and every `list` line's
        self.opens = {}               # market -> its `opens` line's time (the last one's)
        self.houses = {}              # market -> its last `house` line's fields (spot_house.py)
        self.line_bps = None          # the last `line_share` line's bps (None: the lines lend the whole capacity)
        if self.path.exists():
            data = self.path.read_bytes()
            end = data.rfind(b'\n') + 1
            if end != len(data):
                # A line cut short (a crash inside one write): the services stop on it, so it is a fault to show, never
                # something to repair here.
                raise RuntimeError(f'{self.path}: the last line has no newline')
            for line in data[:end].decode().splitlines():
                self.note(*parse_line(line))

    def note(self, pos, t, kind, fields):
        if pos != self.pos + 1 or t < self.time:
            raise RuntimeError(f'{self.path}: line {pos} out of order')
        self.pos, self.time = pos, t
        if kind == 'genesis':
            self.genesis = fields
            for item in filter(None, fields.get('markets', '').split(',')):
                m, e = item.split(':')
                self.markets[int(m)] = int(e)
        elif kind == 'list':
            self.markets.setdefault(int(fields['market']), int(fields['expiry']))
        elif kind in ('opens', 'relists'):
            if kind == 'relists':
                self.markets[int(fields['market'])] = int(fields['expiry'])
            self.opens[int(fields['market'])] = int(fields['at'])
        elif kind == 'line_share':
            if 1 <= int(fields['bps']) <= 10_000:   # credit.rs refuses others; the last applied one counts
                self.line_bps = int(fields['bps'])
        elif kind == 'house':
            self.houses[int(fields['market'])] = dict(fields)
            self.markets.setdefault(int(fields['market']), U64_MAX)
        elif kind in ('lent', 'settled', 'exit'):
            self.outcomes.add((int(fields['market']), kind, int(fields['position'])))
            if kind == 'exit':
                m = int(fields['market'])
                self.recovered[m] = self.recovered.get(m, 0) + int(fields['x'])
        elif kind == 'carryover':
            self.carried[fields['id']] = max(self.carried.get(fields['id'], 0), int(fields['total']))
        if kind in SIGNED_KINDS:
            self.signed[fields['id']] = self.signed.get(fields['id'], 0) + 1
        if kind == 'withdraw_amba':
            import bridge as B
            who = B.address(fields['destination']).hex()
            self.exits[who] = self.exits.get(who, 0) + int(fields['amount'])
        if kind == 'bridge_amba':
            self.bridged[fields['id']] = max(self.bridged.get(fields['id'], 0), int(fields['total']))
        if kind == 'deposit_amba':
            self.deposited[fields['id']] = max(self.deposited.get(fields['id'], 0), int(fields['total']))
        if kind == 'oracle_out':
            key = (int(fields['market']), fields['chain'])
            self.oracle_out[key] = max(self.oracle_out.get(key, 0), int(fields['n']))

    def append(self, kind, **fields):
        """The next line; returns its position."""
        with self.lock:
            if kind != 'genesis' and self.genesis is None:
                raise RuntimeError('the pool log has no genesis')
            t = max(int(self.clock()), self.time)
            if kind == 'relists' and fields['at'] is None:
                fields['at'] = t
            pos = self.pos + 1
            text = ' '.join([str(pos), str(t), kind] + [f'{k}={v}' for k, v in fields.items()])
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                data = (text + '\n').encode()
                if os.write(fd, data) != len(data):
                    raise OSError('a short write to the pool log')
                os.fsync(fd)
            finally:
                os.close(fd)
            self.note(pos, t, kind, {k: str(v) for k, v in fields.items()})
            return pos


def off_vault(c):
    """What a market's rows hold that no Solana vault backs (docs/markets.md), for the
    bridge's 1:1 checks: its credit line L (0 after a settlement), and after a settlement that came up short the part of
    the rows the pool pays in AMBA: D less the recoveries x already paid out (every exit line of the market). Exact:
    the settlement leaves rows R over a custody R - D, and each withdraw then debits its row a + x while the custody
    pays a. 0 for a market without a line (and for a chain whose gateway runs no pool, D counts whole)."""
    book = c.term.market.book if c.term else None
    if book is None or getattr(book, 'credit_owner', NO_OWNER) == NO_OWNER:
        return 0
    pool = c.hub.credit
    paid = pool.log.recovered.get(c.market_id, 0) if pool is not None else 0
    return book.credit_limit + (book.short_d - paid if book.short_d else 0)


def kill_leftovers(pids_path, directory):
    """Services a killed gateway left running: stopped before new ones start (two never share a ring file)."""
    try:
        pids = json.loads(Path(pids_path).read_text())
    except (OSError, ValueError):
        return
    for pid in pids:
        try:
            cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
        except OSError:
            continue
        if b'tensor-credit-svc' in cmdline and str(directory).encode() in cmdline:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


class CreditPool:
    """The pool log, the services, the import pumps and the views (one for the whole gateway: one pool, every market)."""

    def __init__(self, hub, directory, binary, test=False, stakes=None, price_feed=None, feed_s=120.0, line_bps=None):
        """`stakes`: the carryover snapshot (JSON path) whose staked entries the genesis stakes under their owners
        (carryover §4.3); `price_feed`: the Solana RPC (URL or keyfile:...) the Meteora price feed reads (meteora_price.py,
        the genesis flag price_feed=meteora), every `feed_s` seconds; `line_bps`: the share of the capacity the lines
        lend (credit.rs Event::LineShare), appended at start when the log's differs (None: the log's stands)."""
        self.hub = hub
        self.line_bps = line_bps
        self.stakes_path, self.price_feed, self.feed_s = stakes, price_feed, feed_s
        self.feeder = None
        self.dir = Path(directory).resolve()
        self.binary = Path(binary).resolve() if binary else None
        self.test = test
        self.log = PoolLog(self.dir / 'pool.log', lambda: OG.log_time(getattr(hub, 'spot_clock', {})))
        self.procs = {}               # (market, v) -> Popen
        self.chains = {}              # market -> Chain (start)
        self.errors = []
        self.stopping = False
        self.lock = threading.Lock()
        self.route_lock = threading.Lock()   # the signed routes, one at a time (withdrawAmba's check needs it)
        self.carryover = None         # carryover.Carryover: the claims' staked part in, the bridge payouts out
        self.remote_services = None   # multihost.Services: the services on other hosts (--roster)
        # The newest line each market's import was sent for (a restart does not send it again).
        self.imported = {int(k): v for k, v in B.load_state(self.dir / 'imported.json', {}).items()}
        self.houses = {}              # market -> spot_house.SpotHouse (a unified chain's spot house)

    # -- paths --
    def mdir(self, market):
        return self.dir / f'm{market}'

    def ring_template(self, market):
        return str(self.mdir(market) / 'ring-{role}.bin')

    def ring(self, market, v):
        return self.mdir(market) / f'ring-{v}.bin'

    def status_path(self, market, v):
        return self.mdir(market) / f'v{v}' / 'status.json'

    def environment(self, market):
        return {'TC_TERM_CREDIT_RING': self.ring_template(market)}

    # -- the genesis and the services --
    def start(self, chains, houses=()):
        """Line 1 (once), then four services a market chain and an import pump a chain. `houses`: [(unified chain,
        house account)] whose spot section the pool backs too (spot_house.py: its `house` line, its pump; the
        chain's services as a market chain's)."""
        import spot_house as SH  # noqa: PLC0415
        markets = []
        for c in chains:
            if c.oracle is None:
                raise SystemExit('--credit needs --oracle: the markets\' expiries are the oracle\'s definitions')
            if not getattr(c, 'weekly', False):
                markets.append((c.market_id, int(c.oracle.d['expiry'])))
        # A pool started before a market (the next quarter's: docs/markets.md) lists it with a
        # `list` line (credit.rs Event::List) once its quarter starts (`lister`); its genesis stays as written.
        later = [m for m in markets if self.log.genesis is not None and m[0] not in self.log.markets]
        markets = [m for m in markets if m not in later]
        want = dict(GENESIS, first_hour=0 if self.test else 1, test_price=1 if self.test else 0,
                    markets=','.join(f'{m}:{e}' for m, e in sorted(markets)))
        if self.stakes_path:
            import carryover as CO  # noqa: PLC0415
            want['stakes'] = CO.genesis_stakes(json.loads(Path(self.stakes_path).read_text()))
        if self.price_feed:
            want['price_feed'] = 'meteora'
        if self.test and os.environ.get('L1SVC_TEST_UNBOND_S'):
            # TEST only (a TEST pool): a short unstake timer, so a stand-in run sees one end (test_carryover.sh).
            want['unbond_secs'] = int(os.environ['L1SVC_TEST_UNBOND_S'])
        if self.log.genesis is None:
            self.log.append('genesis', **want)
        elif self.log.genesis != {k: str(v) for k, v in want.items()}:
            # Written once, never changed by a restart (as the oracle's markets.json): a market or a flag that differs
            # now is logged, and the log's own genesis stands.
            self.hub.log('credit-genesis-differs', log=self.log.genesis, now={k: str(v) for k, v in want.items()})
        self.set_line_share()
        futures = list(chains)
        chains = futures + [c for c, _ in houses]
        self.chains = {c.market_id: c for c in chains}
        kill_leftovers(self.dir / 'pids.json', self.dir)
        if not self.binary:
            raise SystemExit('--credit needs --credit-svc (tensor-credit-svc)')
        remote = {}
        for c in chains:
            placed = self.placement(c)
            for v in range(4):
                self.status_path(c.market_id, v).parent.mkdir(parents=True, exist_ok=True)
                if v in placed:
                    remote[(c.market_id, v)] = placed[v]
                    continue
                command = [str(self.binary), 'run', '--me', str(v), '--log', str(self.log.path),
                           '--ring', str(self.ring(c.market_id, v)), '--status', str(self.status_path(c.market_id, v)),
                           '--chain', str(c.market_id), '--follow']
                out = (self.mdir(c.market_id) / f'v{v}' / 'service.log').open('a')
                self.procs[(c.market_id, v)] = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                                                                start_new_session=True)
        (self.dir / 'pids.json').write_text(json.dumps([p.pid for p in self.procs.values()
                                                        if isinstance(p, subprocess.Popen)]))
        self.hub.log('credit-services', markets=sorted(self.chains), services=len(self.procs) + len(remote),
                     log=str(self.log.path), test=self.test,
                     hosts={f'{m}:{v}': h for (m, v), h in remote.items()} or None)
        if remote:
            threading.Thread(target=self.keep_remote, args=(remote,), name='credit-remote', daemon=True).start()
        for c in futures:
            threading.Thread(target=self.pump, args=(c,), name=f'credit-pump-{c.symbol}', daemon=True).start()
            threading.Thread(target=self.oracle_pump, args=(c,), name=f'credit-oracle-{c.symbol}',
                             daemon=True).start()
        for c, account in houses:
            self.houses[c.market_id] = SH.SpotHouse(self, c, account)
            self.houses[c.market_id].start()
        if self.price_feed:
            import meteora_price as MP  # noqa: PLC0415
            self.feeder = MP.start(self, self.price_feed, self.feed_s)
        by_id = {c.market_id: c for c in chains}
        for c in futures:
            self.hold_until_quarter(c)
        for market_id, _ in later:
            threading.Thread(target=self.lister, args=(by_id[market_id],), name=f'credit-list-{market_id}',
                             daemon=True).start()

    def weekly_open(self, c):
        expiry = c.oracle.d['expiry']
        previous = self.log.markets.get(c.market_id)
        if previous == expiry:
            return
        if previous is None:
            self.log.append('list', market=c.market_id, expiry=expiry)
        else:
            self.log.append('relists', market=c.market_id, at=None, expiry=expiry)

    def set_line_share(self):
        """Headroom: with the lines at the whole capacity, a small dip in the price average held every
        unstake back (credit.rs: "what stays would not back the credit lent"). A `line_share` line when `line_bps` is set
        and the log's last one differs; once (a restart finds it). An older tensor-credit-svc stops on the line."""
        if self.line_bps is not None and self.log.line_bps != self.line_bps:
            pos = self.log.append('line_share', bps=self.line_bps)
            self.hub.log('credit-line-share', bps=self.line_bps, pos=pos)

    def hold_until_quarter(self, c):
        """A market the pool lists while its trading has not opened (a quarter's market listed ahead of its quarter
        before `lister` waited for the quarter, as on prod 10 December 2026): an `opens` line (credit.rs Event::Opens)
        at its quarter's start, so it takes no share of the split while it cannot trade. Once (a restart finds it)."""
        d = c.oracle.d
        if c.market_id not in self.log.markets or OG.trading_opens(d) is None:
            return
        at = int(d['quarter_start'])
        if d.get('clock') != getattr(self.hub, 'spot_clock', {}).get('clock'):
            at = OG.wall_of(d, at)
        if self.log.opens.get(c.market_id) != at:
            pos = self.log.append('opens', market=c.market_id, at=at)
            self.hub.log('credit-opens', market=c.market_id, at=at, pos=pos)

    def lister(self, c):
        """A market the pool's genesis does not name (a quarter's market added later): its `list` line (market,
        expiry), once its trading opens (its quarter's start: a quarter's market listed ahead of its quarter has its
        board open from the listing, its orders from the quarter: oracle_gateway.trading_opens), so the pool's equal
        split takes it in from its quarter on, never while it cannot trade."""
        d = c.oracle.d
        while not self.stopping and not self.hub.stop.is_set():
            if c.market_id in self.log.markets:
                return
            if OG.log_time(d) >= int(d['t0']) and OG.trading_opens(d) is None:
                pos = self.log.append('list', market=c.market_id, expiry=int(d['expiry']))
                self.hub.log('credit-list', market=c.market_id, expiry=int(d['expiry']), pos=pos)
                return
            time.sleep(1.0)

    # -- validators on separate hosts --
    @staticmethod
    def roster(c):
        return getattr(getattr(c, 'args', None), 'roster', None)

    def placement(self, c):
        """{validator: host} of this market's validators on another host than the gateway's (--roster), whose credit
        services run beside them; {} without a roster."""
        roster = self.roster(c)
        if not roster:
            return {}
        import multihost as MH  # noqa: PLC0415
        view = MH.Roster.load(roster).market(c.market_id)
        return {v: view.endpoints[v]['host'] for v in range(4) if view.endpoints[v]['host'] != view.hub['host']}

    def remote_command(self, market, v):
        """Validator v's service on its host: the same binary path, paths relative to its folder `{oracle}/credit`
        (this directory's layout), and what it shares with this directory (multihost.MirrorSide): the pool log down as
        a replica; its status and its ring's `.posted` (its driver's) up; its ring file up as a tail."""
        m = f'm{market}'
        argv = [str(self.binary), 'run', '--me', str(v), '--log', 'pool.log', '--ring', f'{m}/ring-{v}.bin',
                '--status', f'{m}/v{v}/status.json', '--chain', str(market), '--follow']
        mirror = dict(local=str(self.dir), remote='{oracle}/credit', replica=['pool.log'],
                      up=[f'{m}/v{v}/status.json', f'{m}/ring-{v}.bin.posted'], tail=[f'{m}/ring-{v}.bin'])
        return argv, mirror

    def keep_remote(self, remote):
        """Starts the services on other hosts through the hub and starts each again when it exits or the hub is lost
        (a new Services client), until the pool stops."""
        import multihost as MH  # noqa: PLC0415
        services = None
        while not self.stopping and not self.hub.stop.is_set():
            try:
                if services is None or services.lost():
                    services = MH.Services(self.roster(self.chains[min(self.chains)]), 'credit')
                    self.remote_services = services
                for (market, v), host in remote.items():
                    p = self.procs.get((market, v))
                    if p is not None and p.poll() is None:
                        continue
                    if p is not None:
                        self.hub.log('credit-remote-exit', market=market, validator=v, host=host, code=p.poll())
                    argv, mirror = self.remote_command(market, v)
                    self.procs[(market, v)] = services.start(f'credit-m{market}-v{v}', host, argv,
                                                             cwd='{oracle}/credit', mirrors=[mirror],
                                                             log=f'{{oracle}}/credit/m{market}/v{v}/service.log')
                    self.hub.log('credit-remote-start', market=market, validator=v, host=host)
            except Exception as error:  # noqa: BLE001 - logged; tried again
                self.errors.append(repr(error)[:300])
                del self.errors[:-20]
                self.hub.log('credit-remote-error', error=repr(error)[:300])
                services = None
            self.hub.stop.wait(5.0)

    def stop(self):
        self.stopping = True
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        if self.remote_services is not None:
            self.remote_services.close()

    # -- the imports --
    def posted_rows(self, market, v, row_bytes):
        """Validator v's ring rows its driver posted (PATH.posted counts them), or None before it posted any."""
        path = self.ring(market, v)
        try:
            posted = int(Path(f'{path}.posted').read_text().strip() or 0)
            data = path.read_bytes()
        except (OSError, ValueError):
            return None
        return [data[i * row_bytes:(i + 1) * row_bytes] for i in range(min(posted, len(data) // row_bytes))]

    @staticmethod
    def row_bytes(c):
        """A ring row's bytes in this chain's ring file (80 under TC_NODE_TIME)."""
        return ROW_BYTES_NODE_TIME if c.environment.get('TC_NODE_TIME') == '1' else ROW_BYTES

    def ready_line(self, c, term):
        """The newest credit row of this market that every present validator's driver posted, the same in each:
        (n, value), or None."""
        row_bytes = self.row_bytes(c)
        lines = None
        for v in range(4):
            if v in (term.absent or ()):
                continue
            rows = self.posted_rows(c.market_id, v, row_bytes)
            if rows is None:
                return None
            mine = {}
            for r in rows:
                market, op = struct.unpack_from('<IB', r)
                if market == c.market_id and op == OG.OP_CREDIT:
                    n, value = struct.unpack_from('<QQ', r, 8)
                    mine[n] = (r[:ROW_BYTES], value)
            lines = mine if lines is None else {n: x for n, x in lines.items() if mine.get(n) == x}
        if not lines:
            return None
        n = max(lines)
        return n, lines[n][1]

    def pump(self, c):
        """A market chain's credit imports: the newest line every validator posted, once, until committed."""
        while not self.stopping and not self.hub.stop.is_set():
            try:
                term = c.term
                if term is None or not term.open or (term.market.settlement or {}).get('phase') == 2:
                    time.sleep(0.1)
                    continue
                line = self.ready_line(c, term)
                if line is None or line[0] <= self.imported.get(c.market_id, 0):
                    time.sleep(0.02)
                    continue
                n, value = line
                request = credit_import(term.chain, c.market_id, n, value)
                self.submit(c, request, n)
                with self.lock:
                    self.imported[c.market_id] = n
                    B.save_json(self.dir / 'imported.json', {str(k): v for k, v in self.imported.items()})
            except Exception as error:  # noqa: BLE001 - logged; the pump goes on
                self.errors.append(repr(error)[:300])
                del self.errors[:-20]
                c.log('credit-pump-error', error=repr(error)[:300])
                time.sleep(0.5)

    def submit(self, c, request, n, what='credit-import'):
        """One import, sent again (the same bytes: the chain answers a repeat from its results ring) until a reply
        commits it or refuses it (oracle_gateway.ChainOracle.submit_one)."""
        while not self.stopping and not self.hub.stop.is_set():
            term = c.term
            if term is None or not term.open or term.chain != request[32:64]:
                return None                  # a new term (or chain): the next pass builds the import again
            pend = c._submit(None, request, what, SUBMIT_WAIT_S)
            if pend.reply is not None and pend.done.is_set() and not pend.dropped:
                if pend.reply['admission'] not in (0, 1):
                    c.log(f'{what}-refused', n=n, admission=pend.reply['admission'])
                return pend
            time.sleep(0.2)
        return None

    # -- AMBA back from a market chain's staking list --
    def oracle_pump(self, c):
        """The chain's staking list's AMBA payouts (stake::Event::ToPool) into the pool log, as they come."""
        while not self.stopping and not self.hub.stop.is_set():
            try:
                self.oracle_out_lines(c)
            except Exception as error:  # noqa: BLE001 - logged; the pump goes on
                self.errors.append(repr(error)[:300])
                del self.errors[:-20]
                c.log('credit-pump-error', error=repr(error)[:300])
                time.sleep(0.5)
            time.sleep(0.2)

    def oracle_out_lines(self, c):
        """Each payout every validator's oracle service of the chain shows the same (account, amount, n), in n order
        from the last one appended: an `oracle_out` line for the account's id. A payout one service does not show
        yet waits for it."""
        o = c.oracle
        chain = o.chain_hex if o is not None else None
        if chain is None:
            return
        if getattr(self.hub, 'shared', None) and c.term is None:
            return      # a payout's id is its slot's first key on c, checked against the running term (Chain.first_key)
        services = o.services()
        if len(services) != 4 or not all(services):
            return
        shown = []
        for s in services:
            amba = (s.get('users') or {}).get('amba') or {}
            shown.append({int(p['n']): (int(p['account']), int(p['amount'])) for p in amba.get('payouts') or ()})
        key = (c.market_id, chain)
        done = self.log.oracle_out.get(key, 0)
        for n in sorted(x for x in shown[0] if x > done):
            account, amount = shown[0][n]
            if n != done + amount:
                return              # an earlier payout no longer shown (the status keeps the last 256): never skipped
            if any(x.get(n) != (account, amount) for x in shown[1:]):
                return
            who = self.account_id(c, account)
            if who is None:
                c.log('credit-error', error=f'no root key for account {account}: its AMBA payout waits', n=n)
                return
            at = self.log.append('oracle_out', id=who, market=c.market_id, chain=chain, account=account, n=n,
                                 amount=amount)
            c.log('credit-oracle-out', pool_position=at, account=account, amount=amount, n=n)
            done = n

    # -- the committed stream (Chain.commit and Chain.replay_fault, hub lock held, in position order) --
    def committed(self, c, position, request, chain, replay):
        """`chain`: the chain's outcome as its certified row carries it; `replay`: the gateway's replay of it (None when
        the replay refused or passed the row)."""
        if c.term and replay and replay.get('kind') in ('transfer-out', 'withdraw'):
            request = c.term.market.backup_applied.get(position, request)
        kind = struct.unpack_from('<I', request, 64)[0]
        if chain is None or chain.get('status') != 0:
            return
        if getattr(c, 'unified', False):
            # A unified chain's import (contract 14.7): only its spot house's lines are the pool's (spot_house.py).
            house = self.houses.get(c.market_id)
            if kind == OG.IMPORT_KIND and house is not None:
                import unified_state as US  # noqa: PLC0415
                fields = US.import_fields(request)
                if fields is not None:
                    house.committed(position, fields[1], chain)
            return
        if kind == OG.IMPORT_KIND:
            row = OG.import_row(request)
            if row is None:
                return
            if row[1] == OG.OP_CREDIT:
                self.outcome(c, 'lent', position, lent=chain['notional'])
            elif row[1] == OG.OP_SETTLE:
                d = chain['fills'] | chain['filled'] << 32
                book = c.term.market.book if c.term else None
                if d and (replay is None or book is None or book.short_d != d):
                    # R is the replay's (the outcome carries D alone): without a replay that agrees on D there is none.
                    self.errors.append(f'position {position}: a short settlement the replay does not agree on')
                    c.log('credit-error', position=position, error='a short settlement the replay does not agree on',
                          d=d, replay=book.short_d if book else None)
                    return
                self.outcome(c, 'settled', position, d=d, r=book.short_r if d else 0)
        elif kind == CASH:
            op = request[OG.HEADER_BYTES + 1]
            x = chain['fills'] | chain['filled'] << 32
            if op in (OP_WITHDRAW, OP_TRANSFER_OUT) and x:
                account = struct.unpack_from('<I', request, 72)[0]
                who = self.slot_id(c, account)
                if who is None:
                    c.log('credit-error', position=position, error=f'no root key for account {account}')
                    return
                self.outcome(c, 'exit', position, id=who, x=x)

    def outcome(self, c, kind, position, **fields):
        if (c.market_id, kind, position) in self.log.outcomes:
            return
        fields = dict(market=c.market_id, **fields, position=position)
        if kind == 'exit':
            fields = dict(market=c.market_id, id=fields['id'], x=fields['x'], position=position)
        at = self.log.append(kind, **fields)
        c.log('credit-' + kind, pool_position=at, **{k: v for k, v in fields.items() if k != 'market'})

    # -- accounts --
    def account_id(self, c, account):
        """An account's id in the pool: its first root key's hash as the bridge names it (bridge.recipient), or None.
        The key its first OPEN bound, never moved by a ROOT_CHANGE, so an account upgraded to a passkey keeps its id,
        and its stake, across the change and every later term (a later term's genesis names the changed key:
        Chain.opened_key gave the id of the new key there). With shared USDC, slot `account` on market chain `c`
        (account_key)."""
        import bridge as B
        public = self.account_key(c, account)
        return B.recipient(public).hex() if public else None

    def account_key(self, c, account):
        """The root key behind account_id: the one a stake route's signature must descend from (service.py
        Api.stake_signature, security finding 20).

        With shared USDC each market hands out its own slots (service_api free_account), so a slot number names
        different owners on different markets and no OPEN binds one across them (Hub.bind is off): the key is slot
        `account`'s first key on `c` itself (Chain.first_key: checked against the slot's immutable recipient there),
        so one owner keeps one id on every market it opened with the same key, and another owner of the same number
        on another market gets its own. hub.opened (the binds from before shared USDC) counts only where it is that
        slot's first key on `c`: first checked here, it handed a slot the id of whoever held its number on any
        market first (a stake to the wrong id, its owner refused), or none at all on a market but the first.
        Without shared USDC a slot number is one owner's on every market: the key its first OPEN on any market bound
        (hub.opened), else the chain's opening key."""
        if getattr(self.hub, 'shared', None):
            return c.first_key(account) if c is not None and hasattr(c, 'first_key') else None
        public = self.hub.opened.get(account)
        if public is None and c is not None:
            public = c.opened_key(account)
        if public is None:
            path = self.hub.root / 'key-cache' / f'root-{account:05}.pub'
            public = path.read_bytes() if path.exists() else None
        return public

    def slot_id(self, c, account):
        """The id of slot `account` on market chain `c` (an exit's): its pool id when the key behind that is the
        slot's first key on `c`, else the id of `c`'s own first key for it (the slot number bound to another key on
        another market: security finding 20), else None. With shared USDC the pool id is that already."""
        import bridge as B
        if getattr(self.hub, 'shared', None):
            return self.account_id(c, account)
        public = self.account_key(c, account)
        first_key_is = getattr(c, 'first_key_is', None)
        if public is None or first_key_is is None or first_key_is(account, public):
            return B.recipient(public).hex() if public else None
        a = c.term.market.authority if c.term else None
        for key in (a.opened_init.get(account) if a else None, c.genesis_key(account)):
            if key is not None and first_key_is(account, key):
                return B.recipient(key).hex()
        return None

    def any_chain(self):
        return next(iter(self.chains.values()), None)

    def home(self, name=None):
        """The market chain a stake route's slot is on: the one `name` names (its symbol, key or market id), else the
        first market (GET /v1/config l1.markets[0], whose slot the site's stake routes name), else the pool's first.
        None: `name` names no market."""
        if name not in (None, ''):
            return self.hub.chain(name)
        return self.hub.chains[0] if self.hub.chains else self.any_chain()

    def event(self, body, signer=None):
        """POST /v1/stake: {account, action, amount (stake, withdrawAmba, bridgeAmba, oracleIn), shares (startUnstake;
        omitted or "max": all), destination (withdrawAmba; omitted: it stays in bridge AMBA cash), market and chain
        (oracleIn: the market's symbol or key and its oracle's chain, hex), signature (hex; without legacy signing)}.
        `market` names the market whose slot `account` is (resolve; default the first market's): with shared USDC
        the id is that slot's first key's there, and `signer` (Api.stake_signature) checks the signature there.
        Appended to the log; (status, reply). One at a time."""
        with self.route_lock:
            return self._event(body, signer)

    def _event(self, body, signer):
        action = str(body.get('action'))
        if action not in ACTIONS:
            return 400, {"error": f"action is one of {', '.join(ACTIONS)}"}
        kind = ACTIONS[action][0]
        account, home, who = self.resolve(body)
        if home is None:
            return 404, {"error": "market: one of this gateway's markets (its symbol or key)"}
        if who is None:
            return 404, {"error": "no root key for that account"}
        fields = dict(id=who)
        amount = 0
        destination = None
        if kind in ('stake', 'withdraw_amba', 'bridge_amba', 'oracle_in'):
            amount = int(body['amount'])
            if not 0 < amount <= U64_MAX:
                return 400, {"error": "amount is AMBA atoms, 1 to 2^64 - 1"}
            fields['amount'] = amount
        elif kind == 'start_unstake':
            shares = body.get('shares', 'max')
            amount = U64_MAX if shares in ('max', None) else int(shares)
            if not 0 < amount <= U64_MAX:
                return 400, {"error": "shares is 1 to 2^64 - 1, or max"}
            fields['shares'] = 'max' if amount == U64_MAX else amount
        if kind == 'withdraw_amba':
            import bridge as B
            import carryover as CO
            destination = str(body.get('destination') or CO.ZERO_DESTINATION)
            try:
                B.address(destination)
            except ValueError as error:
                return 400, {"error": f"destination: {error}"}
            fields.update(destination=destination)
        leaving = None
        if kind == 'withdraw_amba' and not self.gateway_bridge() and self.exits_on():
            leaving = self.exit_to(home, account, destination, body)      # into an AMBA market: the validators' bridge
            if isinstance(leaving, tuple):
                return leaving
        elif kind in ('bridge_amba', 'withdraw_amba') and not self.gateway_bridge():
            return 404, {"error": "bridge AMBA needs the gateway's bridge (--bridge, --bridge-mode gateway)"}
        market = chain = None
        if kind == 'oracle_in':
            c, error = self.oracle_chain(body)
            if error:
                return error
            market, chain = c.market_id, c.oracle.chain_hex
            fields = dict(id=who, market=market, chain=chain, account=account, amount=amount)
        if signer is not None:
            error = signer(account, stake_message(who, action, amount, self.log.signed.get(who, 0), destination,
                                                  market, chain),
                           bytes.fromhex(str(body.get('signature', ''))), home)
            if error:
                return 403, {"error": error}
        if kind == 'bridge_amba':
            return self.bridge_in(account, who, amount, action)
        if kind == 'withdraw_amba':
            return self.withdraw_amba(account, who, amount, destination, action, leaving and dict(
                id=who, seq=self.log.signed.get(who, 0), key=leaving.hex(), signature=str(body.get('signature', ''))))
        at = self.log.append(kind, **fields)
        return 200, dict(self.reply(at), account=f'l1-account-{account}', id=who, action=action)

    def market_chain(self, name):
        """The pool's market chain `name` names (its symbol, key or number), or None."""
        return next((x for x in self.chains.values() if str(name) in (x.symbol, x.key, str(x.market_id))), None)

    def oracle_chain(self, body):
        """oracleIn's market chain: (Chain, None), or (None, (status, reply)). The chain the body names must be the
        market's oracle's chain now (the one the root signed for): a list on another chain would never credit it."""
        c = self.market_chain(body.get('market', ''))
        if c is None or c.oracle is None:
            return None, (404, {"error": "market: one of this pool's markets with an oracle (its symbol)"})
        chain = c.oracle.chain_hex
        if chain is None or not c.oracle.ready.is_set():
            return None, (503, {"error": "the market's oracle services are not running yet; try again in a moment"})
        if str(body.get('chain', '')).lower() != chain:
            return None, (409, {"error": "chain: the market's oracle chain now (GET /v1/l1/oracle?market=)",
                                "chain": chain})
        return c, None

    def oracle_in_message(self, body):
        """What the account's root signs for an oracleIn of `amount` to `market` now: {message: hex, id, seq, market,
        chain}, or an error. The signature then goes to POST /v1/stake with action oracleIn."""
        who = body.get('account')
        if isinstance(who, int) or str(who).isdigit():
            body = dict(body, account=f'l1-account-{int(who)}')
        account, home, who = self.resolve(body)
        if home is None:
            return 404, {"error": "market: one of this pool's markets with an oracle (its symbol)"}
        if who is None:
            return 404, {"error": "no root key for that account"}
        amount = int(body.get('amount', 0))
        if not 0 < amount <= U64_MAX:
            return 400, {"error": "amount is AMBA atoms, 1 to 2^64 - 1"}
        c = self.market_chain(body.get('market', ''))
        chain = body.get('chain') or (c.oracle.chain_hex if c is not None and c.oracle is not None else '')
        c, error = self.oracle_chain(dict(body, chain=chain or ''))
        if error:
            return error
        seq = self.log.signed.get(who, 0)
        message = stake_message(who, 'oracleIn', amount, seq, None, c.market_id, c.oracle.chain_hex)
        return 200, {"message": message.hex(), "account": f'l1-account-{account}', "id": who, "seq": seq,
                     "market": c.key, "chain": c.oracle.chain_hex, "amount": str(amount),
                     "then": "POST /v1/stake {account, action: oracleIn, market, chain, amount, signature: the root's "
                             "signature of message}"}

    def gateway_bridge(self):
        bridge = self.hub.bridge
        return bridge is not None and getattr(bridge, 'mode', None) != 'validators'

    def bridge_in(self, account, who, amount, action):
        """bridgeAmba: `amount` of the account's bridge AMBA cash into its free AMBA, as the next moved-in total. The
        bridge's cash counts the log's total at once (bridge.Bridge.cash), so it is never spent twice."""
        bridge = self.hub.bridge
        with bridge.account_lock(account), self.hub.lock:
            if bridge.cash(account, 'AMBA') < amount:
                return 409, {"error": "bridge AMBA cash is less than the amount"}
            total = self.log.bridged.get(who, 0) + amount
            at = self.log.append('bridge_amba', id=who, total=total)
        self.hub.bump()
        return 200, dict(self.reply(at), account=f'l1-account-{account}', id=who, action=action, total=total)

    # -- AMBA out of the pool into an AMBA market (the validators' bridge; driver/pool_exits.py) --
    def exits_on(self):
        """Whether the validators count the pool's exits: their bridge, and their own pool services' files on this host
        (with a roster they are on other hosts: not built)."""
        return getattr(self.hub.bridge, 'mode', None) == 'validators' and not any(
            getattr(c.args, 'roster', None) for c in self.hub.chains)

    def exits_config(self, market, chains):
        """The bridge config's `poolExits` for `market`'s validators: validator v's own pool service is the one it runs
        for `market`, or (a market the pool lends nothing: no service there) for the pool's first market. Every one
        replays the same log."""
        market = market if market in self.chains else min(self.chains, default=market)
        return dict(log=str(self.log.path), proofs=str(self.dir / 'pool-exits.jsonl'),
                    status=str(self.mdir(market) / 'v{role}' / 'status.json'), chains=[c.hex() for c in chains])

    def exit_to(self, home, account, destination, body):
        """The owner's key when `destination` is that same key's account on the AMBA market `toMarket` (its slot
        `toAccount`, l1-account-<n>: open, or keyless with the key's two KEY parts waiting there, which this exit
        opens), else (status, error). The validators check the same on their own (pool_exits.proven)."""
        import bridge as B
        import bridge_validators as BV
        bridge, c = self.hub.bridge, self.hub.chain(body.get('toMarket')) if body.get('toMarket') else None
        if c is None or c.term is None or not (getattr(c, 'spot', False) or getattr(c, 'unified', False)) or \
                not bridge.amba_on(c):
            return 400, {"error": "toMarket names the AMBA market the AMBA goes to", "code": "wrong-market"}
        key, now = self.account_key(home, account), home.root_key(account)
        if key is None or key != now:
            return 409, {"error": "this account's key was upgraded since it staked: its AMBA can't leave yet",
                         "code": "key-changed"}
        slot = str(body.get('toAccount', ''))
        if not slot.startswith('l1-account-'):
            return 400, {"error": "toAccount is l1-account-<n>"}
        slot, who = int(slot[len('l1-account-'):]), B.address(destination)
        a = c.term.market.authority
        if not 0 <= slot < len(c.term.market.book.rows):
            return 400, {"error": "toAccount is l1-account-<n>"}
        if a.keyed(slot):
            mine = c.bridge_recipient(slot) == who and any(
                who == BV.recipient(chain, key) for chain in [c.term.chain, *c.past_chain_ids()])
        else:
            named = BV.sha(key)
            mine = who == BV.recipient(c.term.chain, key) and a.joined(named, slot) == key and \
                a.funded_for(slot) in (0, BV.funding_tag(named))
        if not mine:
            return 409, {"error": "the destination is not this key's own account on that market", "code": "not-yours"}
        with self.hub.lock:
            bridge.touch(slot)             # its ledger and the keys waiting there are read first
            bridge.save()
        return key

    def prove_exit(self, proof):
        """The exit's proof, on disk before its line: the validators count no line without one, so a line alone would
        leave the AMBA in neither place. One left without its line proves nothing (its sequence number is the next
        signed line's, whose own proof follows it)."""
        path = self.dir / 'pool-exits.jsonl'
        with open(path, 'ab') as f:
            if f.tell():
                with open(path, 'rb') as r:
                    r.seek(-1, 2)
                    if r.read(1) != b'\n':
                        f.write(b'\n')      # a proof cut short by a crash stays on its own line
            f.write(json.dumps(proof).encode() + b'\n')
            f.flush()
            os.fsync(f.fileno())

    def withdraw_amba(self, account, who, amount, destination, action, proof=None):
        """withdrawAmba: checked against the lead service's state once it has read the whole log (route lock held: no
        other signed line comes between, and no other line takes free AMBA), so the line applies; then appended, and a
        payout to the destination recorded (carryover.Carryover.owe)."""
        until = time.monotonic() + STATUS_WAIT_S * 3
        lead = self.lead()
        while (not lead or lead.get('pos', 0) < self.log.pos) and time.monotonic() < until:
            time.sleep(0.02)
            lead = self.lead()
        if not lead or lead.get('pos', 0) < self.log.pos:
            return 503, {"error": "the pool's service has not read the log yet; try again in a moment"}
        mine = next((a for a in lead.get('accounts', []) if a.get('id') == who), {})
        came = mine.get('carried', 0) + mine.get('bridged', 0) + mine.get('deposited', 0)
        went = mine.get('out', 0)
        if amount > mine.get('free', 0):
            return 409, {"error": "not that much free AMBA (unstake first)", "free": str(mine.get('free', 0))}
        if went + amount > came:
            return 409, {"error": "more than came in from the bridge's vault (carried, bridged and deposited, less out)",
                         "in": str(came), "out": str(went)}
        if proof:
            self.prove_exit(proof)
        at = self.log.append('withdraw_amba', id=who, amount=amount, destination=destination)
        if self.carryover is not None and not proof:
            self.carryover.owe(who, at, amount, destination, account)
        out = dict(self.reply(at), account=f'l1-account-{account}', id=who, action=action, destination=destination)
        if self.carryover is not None and not proof:
            self.carryover.pay()
        self.hub.bump()
        return 200, out

    def lead(self):
        """The lead service's status (the first market's validator 0), or None."""
        return self.status(min(self.chains), 0) if self.chains else None

    def bridge_flow(self, who):
        """(moved in, returned, carried) of an id's AMBA and the pool, for the bridge's AMBA cash and 1:1 check: the
        log's bridge_amba total (counted when appended), the lead service's applied withdraw_amba total (counted once
        applied: a lag only holds cash back) and the log's carryover total (the staked part of its claims)."""
        lead = self.lead()
        mine = next((a for a in (lead or {}).get('accounts', []) if a.get('id') == who), {})
        return self.log.bridged.get(who, 0), int(mine.get('out', 0)), self.log.carried.get(who, 0)

    def test_event(self, kind, body):
        """TEST routes (a pool whose genesis takes test prices): POST /v1/stake/price {price}, POST /v1/stake/test-amba
        {account, amount}."""
        if not self.test or (self.log.genesis or {}).get('test_price') != '1':
            return 404, {"error": "this pool takes no test events (a TEST pool: --credit-test)"}
        if kind == 'price':
            price = int(body['price'])
            if not 0 < price <= U64_MAX:
                return 400, {"error": "price is USDC atoms per whole AMBA x 10^6"}
            return 200, self.reply(self.log.append('price', price=price))
        account, _, who = self.resolve(body)
        if who is None:
            return 404, {"error": "no root key for that account"}
        amount = int(body['amount'])
        if not 0 < amount <= U64_MAX:
            return 400, {"error": "amount is AMBA atoms"}
        return 200, dict(self.reply(self.log.append('test_amba', id=who, amount=amount)),
                         account=f'l1-account-{account}', id=who)

    def resolve(self, body):
        """A stake route's (account, market chain, id): slot `account` (l1-account-<n>) on the market `body` names
        (home: an oracleIn's list's; else the first market's), its id that slot's (account_id); chain None when the
        market is unknown, id None when the slot has no key there."""
        who = str(body.get('account', ''))
        if not who.startswith('l1-account-'):
            raise ValueError('account is l1-account-<n>')
        account = int(who[len('l1-account-'):])
        c = self.home(body.get('market'))
        return account, c, self.account_id(c, account) if c is not None else None

    def deposit_check(self, body):
        """POST /v1/stake/deposit {account, market?}: AMBA the account deposited on Solana to its pool id (the
        recipient to deposit to: `recipient`, its Solana form) comes into its free AMBA now, and is read on every poll
        from now on (carryover.Carryover.poll_deposits). Signs nothing and moves nothing but what Solana shows."""
        import bridge as B
        account, home, who = self.resolve(body)
        if home is None:
            return 404, {"error": "market: one of this gateway's markets (its symbol or key)"}
        if who is None:
            return 404, {"error": "no root key for that account"}
        carry = getattr(self, 'carryover', None)
        if carry is None or not carry.deposits_on():
            return 404, {"error": "deposits to the pool need the validators' bridge and a Solana reader"}
        carry.watch(who)
        read = carry.poll_deposits([who])
        free, total = read.get(who, (0, self.log.deposited.get(who, 0)))
        self.hub.bump()
        return 200, {"account": f'l1-account-{account}', "id": who, "recipient": B.b58encode(bytes.fromhex(who)),
                     "onSolana": str(free), "credited": str(total)}

    def reply(self, at):
        """The line's position and, once the lead service read it (or STATUS_WAIT_S passed), whether it refused it."""
        until = time.monotonic() + STATUS_WAIT_S
        lead = None
        while time.monotonic() < until:
            lead = self.status(min(self.chains), 0) if self.chains else None
            if lead and lead.get('pos', 0) >= at:
                break
            time.sleep(0.02)
        if not lead or lead.get('pos', 0) < at:
            return {"position": at, "status": "logged"}
        refused = next((r for r in lead.get('refused', []) if r.get('pos') == at), None)
        return {"position": at, "status": "refused" if refused else "applied",
                "reason": refused.get('reason') if refused else None}

    # -- views --
    def status(self, market, v):
        try:
            return json.loads(self.status_path(market, v).read_text())
        except (OSError, ValueError):
            return None

    def services(self):
        return {m: [self.status(m, v) for v in range(4)] for m in sorted(self.chains)}

    def view(self, account=None, chain=None):
        """GET /v1/stake: the pool as the services see it (the lead's view, every service's position and fingerprint,
        whether they agree), the log, and with ?account= that account's id, position and signing sequence."""
        services = self.services()
        flat = [s for rows in services.values() for s in rows]
        lead = flat[0] if flat else None
        fingerprints = {(s['pos'], s.get('fingerprint')) for s in flat if s}
        out = {"pool": {k: lead.get(k) for k in ('params', 'price', 'pool', 'capacity', 'lendable', 'lineBps',
                                                 'allocated', 'open', 'markets', 'minted', 'totalAmba', 'flows',
                                                 'deposited', 'oracle', 'supply')}
                        if lead else None,
               "accounts": [{k: a.get(k) for k in ('id', 'free', 'shares', 'unbonding', 'unbondTs', 'unbondEnds',
                                                   'carried', 'bridged', 'deposited', 'out', 'carryoverOwner',
                                                   'toOracle', 'fromOracle')}
                            for a in (lead or {}).get('accounts', [])
                            if 'carried' in a or 'toOracle' in a or 'deposited' in a],
               "log": {"path": str(self.log.path), "position": self.log.pos, "time": self.log.time,
                       "genesis": self.log.genesis, "test": self.test},
               "services": {str(m): [None if s is None else {k: s.get(k) for k in (
                   'me', 'pos', 'fingerprint', 'ringFile', 'posted', 'ringRows', 'stopped', 'ringError')}
                                     for s in rows] for m, rows in services.items()},
               "agreed": bool(flat) and all(flat) and len(fingerprints) == 1,
               "running": {f'{m}:{v}': p.poll() is None for (m, v), p in self.procs.items()},
               "imported": {str(k): v for k, v in self.imported.items()},
               "refused": lead.get('refused', [])[-20:] if lead else [], "exits": lead.get('exits', []) if lead else [],
               "carryover": self.carryover.summary(lead) if self.carryover is not None else None,
               # Whether AMBA deposited on Solana to an owner's pool id comes in (POST /v1/stake/deposit): the site shows
               # its control by this, with no Solana read of its own.
               "poolDeposits": self.carryover is not None and self.carryover.deposits_on(),
               "feed": self.feeder.view() if self.feeder is not None else None,
               "unclaimed": lead.get('unclaimed') if lead else None,
               # The operator's market maker on a unified chain's spot section (spot_house.py), and the pool's view
               # of its house (the `house` lines: account, settings, samples counted).
               "spotHouse": [h.view() for _, h in sorted(self.houses.items())] or None,
               "houses": lead.get('houses') if lead else None,
               "errors": self.errors[-5:] + (self.carryover.errors[-5:] if self.carryover is not None else [])}
        if account is not None:
            who = self.account_id(chain, account)
            out['account'] = self.account(who, lead) if who else None
        return out

    def account(self, who, lead=None):
        """One id's AMBA: free (its balance), its position (shares, unbonding, value) and its signing sequence."""
        if lead is None:
            flat = [s for rows in self.services().values() for s in rows]
            lead = flat[0] if flat else None
        mine = next((a for a in (lead or {}).get('accounts', []) if a.get('id') == who), None)
        return {"id": who, "amba": str((mine or {}).get('free', 0)), "position": mine,
                "exits": [e for e in (lead or {}).get('exits', []) if e.get('id') == who],
                "signedEvents": self.log.signed.get(who, 0),
                # AMBA from the bridge's vault and back (section 4): carried in staked, bridged in, out to bridge cash.
                "carried": str((mine or {}).get('carried', 0)), "bridged": str((mine or {}).get('bridged', 0)),
                "out": str((mine or {}).get('out', 0)),
                # AMBA its owner deposited on Solana to its pool id (deposit_amba lines).
                "deposited": str((mine or {}).get('deposited', 0)),
                # AMBA to market chains' staking lists (oracleIn) and back from them (their ToPool payouts).
                "toOracle": str((mine or {}).get('toOracle', 0)), "fromOracle": str((mine or {}).get('fromOracle', 0))}

    def market(self, c):
        """A market's line as the chain holds it (the gateway's replay) and as the pool sees it."""
        book = c.term.market.book if c.term else None
        lead = self.status(c.market_id, 0)
        pool = next((m for m in (lead or {}).get('markets', []) if m.get('market') == c.market_id), None)
        if book is None:
            return {"pool": pool}
        return {"owner": None if book.credit_owner == 0xFFFFFFFF else f'l1-account-{book.credit_owner}',
                "limit": str(book.credit_limit), "shortD": str(book.short_d), "shortR": str(book.short_r),
                "custody": str(book.total - book.credit_limit), "pool": pool}
