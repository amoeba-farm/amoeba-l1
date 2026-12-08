"""The index reporter: real RAMX / NANDX index values into the L1's oracle (LIVE; replaces the test sequencer's fake
prices on the production line).

Every --oracle-feed-every seconds (default 60) it reads its SOURCE and writes each market's inbox
(oracle_gateway.ChainOracle.feed_value: `seq`, then `TICKER VALUE TS`, VALUE at 6 decimals, TS the source's own unix
time). The leader's oracle service takes each new inbox once (tensor/model/src/intake.rs): a new value is a bonded
claim (Commit, then Reveal) on the market's feed source, through the oracle's rules unchanged; anything else is a poke
that moves the oracle's clock (so the listing, a claim's finalization, the close at expiry and the settlement fall
due). That batch is then noted by every validator's service on the chain and accepted at the quorum like any other: one
value, at the leader, ordered by the chain. A source that fails still sends the heartbeat.

The market's index (oracle_gateway.market_fields) is the contract's live value: the board's base (markets.json `base`,
100,000,000 at value decimals 6: 100, the Solana board's) at the listing, moved by the source's change since then, i.e.
base x value / value at listing, on the card's grid at tick value / 200,000 (genesis.TERMS [0, 200000, 2000]): the
listing's index is 100, tick 500, and a fed move of 1 % moves it 1 point (5 ticks). A market defined before the base was
recorded lists at 1,000,000 (tensor/model/src/feed.rs BASE), on its chain's older terms [700000, 1000, 2000] tick 300.

SOURCE:
  solana-api[=URL]   the Solana site's index (api/api sampler.rs; default https://api.amoeba.farm/v1/markets?all=1:
                     each product's newest `index` {value, ts}). Public, no key. NOTE: the Solana oracle's boards
                     closed on 2026-12-01 19:13 UTC; the API still serves its last reading (100 for both).
  file:PATH          a JSON file the owner or a fetcher keeps: {"RAMX": "100.25", "NANDX": {"value": "99.5",
                     "ts": 1796300000}} (decimal strings; ts: the source's own time, by default the file's
                     modification time; null: none, the leader's clock stamps the claim).
  fixed:RAMX=100,NANDX=100   fixed values, each read a fresh print stamped by the leader's clock (production's default:
                     fixed at 100, as on Solana).

  python3 index_feed.py read SOURCE          what the source gives now (no chain)
"""
import json
import os
import sys
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

DECIMALS = 6
SOLANA_API = 'https://api.amoeba.farm/v1/markets?all=1'
USER_AGENT = 'amoeba-l1-index-feed/1'


def atoms(text):
    """A decimal string at DECIMALS, as a whole number (refused unless positive)."""
    try:
        v = Decimal(str(text)).scaleb(DECIMALS)
    except InvalidOperation as error:
        raise ValueError(f'not a number: {text!r}') from error
    if not v.is_finite() or v <= 0 or v != v.to_integral_value():
        raise ValueError(f'not a positive value at {DECIMALS} decimals: {text!r}')
    return int(v)


class SolanaApi:
    """The Solana site's index per product (its API's /v1/markets?all=1): of the markets with an index, the newest."""

    def __init__(self, url=SOLANA_API):
        self.url = url
        self.name = f'solana-api={url}'

    def read(self):
        req = urllib.request.Request(self.url, headers={'User-Agent': USER_AGENT, 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=20) as r:
            markets = json.loads(r.read())['markets']
        out = {}
        for m in markets:
            index = m.get('index')
            if not isinstance(index, dict) or index.get('value') is None:
                continue
            symbol, ts = m.get('symbol'), int(index.get('ts') or 0)
            if symbol and (symbol not in out or ts > out[symbol][1]):
                out[symbol] = (atoms(index['value']), ts)
        return out


class FileSource:
    """A JSON file of values the owner or a fetcher keeps (read every time)."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = f'file:{path}'

    def read(self):
        data = json.loads(self.path.read_text())
        mtime = int(self.path.stat().st_mtime)
        out = {}
        for symbol, v in data.items():
            if isinstance(v, dict):
                # "ts": the source's own time; null or 0: none (the leader's clock stamps the claim).
                out[symbol] = (atoms(v['value']), int(v['ts'] or 0) if 'ts' in v else mtime)
            else:
                out[symbol] = (atoms(v), mtime)
        return out


class Fixed:
    """Fixed values (fixed at 100, as on Solana: RAMX=100, NANDX=100, fed continuously).
    Each read is a fresh print: no source time of its own (0), so the leader's clock stamps each claim (intake.rs), it
    is always newer than the source's last print, and the mark's age gate (--oracle-mark-max-age) passes."""

    def __init__(self, spec):
        self.values = {k: atoms(v) for k, v in (p.split('=') for p in spec.split(',') if p)}
        self.name = f'fixed:{spec}'

    def read(self):
        return {k: (v, 0) for k, v in self.values.items()}


def source(spec):
    if spec == 'solana-api' or spec.startswith('solana-api='):
        return SolanaApi(spec.partition('=')[2] or SOLANA_API)
    if spec.startswith('file:'):
        return FileSource(spec[len('file:'):])
    if spec.startswith('fixed:'):
        return Fixed(spec[len('fixed:'):])
    raise SystemExit(f'--oracle-feed: solana-api[=URL] | file:PATH | fixed:SYM=V,..., not {spec!r}')


class Reporter:
    """Reads the source every `every` seconds and writes each live market's inbox (a value, else a heartbeat)."""

    def __init__(self, src, chains, every=60.0, log=None, stop=None):
        self.src, self.chains, self.every = src, chains, float(every)
        self.log = log or (lambda event, **f: print(json.dumps(dict(event=event, **f)), flush=True))
        self.stop = stop
        self.last = {}          # symbol -> (value, ts) last written
        self.error = None
        self.rounds = 0

    def once(self):
        try:
            values = self.src.read()
            if self.error:
                self.log('index-feed-recovered', source=self.src.name)
            self.error = None
        except Exception as error:  # noqa: BLE001 - logged; the heartbeat still goes out
            values = {}
            if repr(error)[:200] != self.error:
                self.error = repr(error)[:200]
                self.log('index-feed-error', source=self.src.name, error=self.error)
        for c in self.chains:
            o = c.oracle
            if o is None or not o.live:
                continue
            got = values.get(c.symbol)
            try:
                o.feed_value(got[0] if got else None, got[1] if got else None)
            except Exception as error:  # noqa: BLE001
                self.log('index-feed-error', market=c.symbol, error=repr(error)[:200])
                continue
            if got and self.last.get(c.symbol, (None,))[0] != got[0]:
                self.last[c.symbol] = got
                self.log('index-feed', market=c.symbol, source=self.src.name, value=got[0], decimals=DECIMALS,
                         sourceTs=got[1])
        self.rounds += 1

    def run(self):
        self.log('index-feed-start', source=self.src.name, every_s=self.every,
                 markets=[c.symbol for c in self.chains if c.oracle is not None and c.oracle.live])
        while not (self.stop and self.stop.is_set()):
            self.once()
            if self.stop:
                self.stop.wait(self.every)
            else:
                time.sleep(self.every)


def main():
    if len(sys.argv) != 3 or sys.argv[1] != 'read':
        raise SystemExit(__doc__)
    src = source(sys.argv[2])
    for symbol, (value, ts) in sorted(src.read().items()):
        print(json.dumps(dict(symbol=symbol, value=value, decimals=DECIMALS, display=str(Decimal(value).scaleb(-DECIMALS)),
                              sourceTs=ts, sourceAgeS=int(time.time()) - ts if ts else None)))


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    main()
