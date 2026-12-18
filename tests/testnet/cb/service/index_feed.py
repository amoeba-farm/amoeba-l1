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
  board              each market's board definition (service.py --oracle-boards; amoeba.l1.board.v1): every source
                     read by its own `fetch` kind (FETCHERS below: cfm, file, fixed), one inbox line per source
                     (`PRODUCT.KEY VALUE TS`), feeding that source's head. The definitions say what is read; this file
                     only knows how to read each kind.

FETCH KINDS (a board source's `fetch`):
  cfm     {"series": N, "label": L, "category": URL, ...}: CFM's (memorymarket.com) public "Latest" price of series N
          from its category page (one read per page per round, cached --oracle-fetch-every), the row's label checked
          against L, the source time the publisher's update time on the page. If the site does not answer, the latest
          copy the Wayback Machine holds of that page (same parser, same publisher time). Values in USD at 6 decimals.
  file    {"path": P, "key": K}: P's JSON {K: "12.5" | {"value": "12.5", "ts": T}} (no K: no value yet).
  fixed   {"value": "12.5"}: a fixed value, stamped by the leader's clock.

  python3 index_feed.py read SOURCE          what the source gives now (no chain)
  python3 index_feed.py read-board FILE      what a board definition's sources give now (no chain)
"""
import calendar
import html
import http.client
import ipaddress
import json
import os
import re
import sys
import time
import urllib.parse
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


# ---------------------------------------------------------------- board definitions: fetch kinds

WAYBACK_CDX = 'https://web.archive.org/cdx/search/cdx'


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200:
            raise RuntimeError(f'{url}: HTTP {r.status}')
        return r.read().decode('utf-8', errors='replace')


CFM_ROW = re.compile(r'/price/[a-z]+/(\d+)">([^<]+)</a></b></td> <td><b class="new-price[^"]*">\s*([0-9,]+(?:\.[0-9]+)?)\s*<')
CFM_TIME = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \(UTC\+0\)')


def cfm_rows(page):
    """{series: (label, price text, publisher time)} of a CFM category page. Each row's time is the page's update stamp
    nearest before it (a page with several sections carries one per section), else the page's first."""
    text = ' '.join(page.split())
    times = [(m.start(), calendar.timegm(time.strptime(m[1], '%Y-%m-%d %H:%M'))) for m in CFM_TIME.finditer(text)]
    out = {}
    for m in CFM_ROW.finditer(text):
        before = [t for at, t in times if at < m.start()]
        ts = before[-1] if before else (times[0][1] if times else 0)
        out[int(m[1])] = (' '.join(html.unescape(m[2]).split()), m[3].replace(',', ''), ts)
    return out


class CfmPages:
    """CFM category pages, each read at most once per `every` seconds (direct, else the Wayback Machine's newest
    copy). A shared cache: every board's cfm sources on one page cost one read."""

    def __init__(self, every=900.0, get=_get):
        self.every, self.get = float(every), get
        self.cache = {}             # url -> (read at, rows, via)

    def wayback(self, url):
        stripped = url.split('://', 1)[1]
        cdx = self.get(f'{WAYBACK_CDX}?url={urllib.parse.quote(stripped)}&filter=statuscode:200'
                              f'&fl=timestamp&limit=-1', timeout=60)
        stamps = [line.strip() for line in cdx.splitlines() if line.strip().isdigit()]
        if not stamps:
            raise RuntimeError(f'{url}: no Wayback copy')
        return self.get(f'https://web.archive.org/web/{stamps[-1]}id_/{url}', timeout=60), f'wayback:{stamps[-1]}'

    def rows(self, url):
        now = time.time()
        hit = self.cache.get(url)
        if hit and now - hit[0] < self.every:
            return hit[1]
        try:
            page, via = self.get(url), 'direct'
        except Exception as direct:  # noqa: BLE001 - the archive's copy instead
            try:
                page, via = self.wayback(url)
            except Exception as archived:  # noqa: BLE001
                if hit:             # the last good read stands (its publisher time says how old it is)
                    return hit[1]
                raise RuntimeError(f'{url}: {direct!r}; Wayback: {archived!r}') from None
        rows = cfm_rows(page)
        if not rows:
            raise RuntimeError(f'{url} ({via}): no CFM price rows on the page')
        self.cache[url] = (now, rows, via)
        return rows


def fetch_cfm(f, pages):
    rows = pages.rows(f['category'])
    got = rows.get(int(f['series']))
    if got is None:
        raise RuntimeError(f'CFM series {f["series"]} is not on {f["category"]}')
    label, price, ts = got
    if label != ' '.join(f['label'].split()):
        raise RuntimeError(f'CFM series {f["series"]}: the page says {label!r}, the board {f["label"]!r}')
    return atoms(price), ts


def fetch_file(f, _pages):
    v = json.loads(Path(f['path']).read_text()).get(f['key'])
    if v is None:
        return None             # nothing for this source yet
    if isinstance(v, dict):
        return atoms(v['value']), int(v.get('ts') or 0)
    return atoms(v), int(Path(f['path']).stat().st_mtime)


def fetch_fixed(f, _pages):
    return atoms(f['value']), 0


def spot_window(batches, end_ms, window_s, start_ms=None):
    """Newest first, across term boundaries. A tile is [start, end). If empty, step back
    by whole tiles to the last one with distinct owners. Accumulate before rounding."""
    width = window_s * 1000
    if width <= 0:
        raise ValueError('a positive spot window is required')
    start = end_ms - width if start_ms is None else start_ms
    if start >= end_ms or start < end_ms - width:
        raise ValueError('spot start must be inside the requested window')
    bucket, quote, lots = None, 0, 0
    for batch in batches:
        for f in batch:
            t = f['ms']
            if t >= end_ms:
                continue
            # Historical holds use the fixed Friday-08:00 tile grid. Moving
            # the clock through an empty stretch must not change the held VWAP.
            anchor = 115_200_000
            tile = 0 if t >= start else 1 + (start - 1 - anchor) // width - (t - anchor) // width
            if bucket is not None and tile > bucket:
                return quote, lots
            if f['taker'] == f['maker'] or (f.get('takerKey') and f['takerKey'] == f.get('makerKey')):
                continue
            bucket = tile
            lots += f['qty']
            quote += f['cost'] * f['qty']
    return quote, lots


def local_spot(f, gateway, **bounds):
    """Read only our gateway. Direct loopback HTTP, with no proxy or redirects."""
    u = urllib.parse.urlsplit(f.get('gateway') or gateway)
    if (u.scheme != 'http' or u.path not in ('', '/') or u.username or u.password or u.query or u.fragment
            or not (u.hostname == 'localhost' or ipaddress.ip_address(u.hostname).is_loopback)):
        raise ValueError('l1-spot needs a loopback HTTP gateway')
    symbol = urllib.parse.quote(str(f.get('market', 5)), safe='')
    query = urllib.parse.urlencode(dict(window_s=int(f.get('window_s', 17280)), **bounds))
    conn = http.client.HTTPConnection(u.hostname, u.port)
    try:
        conn.request('GET', f'/v1/markets/{symbol}/spot-window?{query}')
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f'spot gateway returned HTTP {reply.status}')
        return json.load(reply)
    finally:
        conn.close()


def spot_sample(row):
    lots = row['lots']
    # Spot and futures both specify 10,000 AMBA per lot. One cost unit is
    # one USDC atom per lot, already the board source's six-decimal scale.
    return ((2 * row['quote'] + lots) // (2 * lots), row['ts']) if lots else None


def fetch_l1_spot(f, pages):
    return spot_sample(local_spot(f, getattr(pages, 'gateway', 'http://127.0.0.1:4500')))


FETCHERS = {'l1-spot': fetch_l1_spot, 'cfm': fetch_cfm, 'file': fetch_file, 'fixed': fetch_fixed}


class BoardSource:
    """Each market's board definition (the copy its oracle adopted: oracle_gateway.adopt_board): every source read
    by its fetch kind. A source that fails is left out of the file (its head keeps its last print) and logged."""
    name = 'board'
    per_market = True

    def __init__(self, fetch_every=900.0, pages=None):
        self.pages = pages or CfmPages(fetch_every)
        self.boards = {}            # path -> definition
        self.errors = {}            # (product, key) -> last error

    def board(self, path):
        if path not in self.boards:
            self.boards[path] = json.loads(Path(path).read_text())
        return self.boards[path]

    def read_market(self, path, log=None):
        b = self.board(path)
        out = {}
        for s in b['sources']:
            f = s.get('fetch') or {}
            fetcher = FETCHERS.get(f.get('kind'))
            where = (b['product'], s['key'])
            try:
                if fetcher is None:
                    raise RuntimeError(f'no fetcher for kind {f.get("kind")!r}')
                got = fetcher(f, self.pages)        # None: no value yet (not an error)
                if got is not None:
                    out[s['key']] = got
                if self.errors.pop(where, None) and log:
                    log('index-feed-recovered', market=b['product'], source=s['key'])
            except Exception as error:  # noqa: BLE001 - the others still go out
                text = repr(error)[:200]
                if self.errors.get(where) != text and log:
                    log('index-feed-error', market=b['product'], source=s['key'], error=text)
                self.errors[where] = text
        return out

    def read(self):
        raise RuntimeError('a board source is read per market (Reporter)')


def source(spec, fetch_every=900.0):
    if spec == 'board':
        return BoardSource(fetch_every)
    if spec == 'solana-api' or spec.startswith('solana-api='):
        return SolanaApi(spec.partition('=')[2] or SOLANA_API)
    if spec.startswith('file:'):
        return FileSource(spec[len('file:'):])
    if spec.startswith('fixed:'):
        return Fixed(spec[len('fixed:'):])
    raise SystemExit(f'--oracle-feed: solana-api[=URL] | file:PATH | fixed:SYM=V,... | board, not {spec!r}')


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
        if getattr(self.src, 'per_market', False):
            return self.once_boards()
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
            # A source names products (RAMX); a quarter's market (RAMX-27Q1) reads its product's value.
            got = values.get(c.symbol) or values.get(getattr(c, 'product', None) or c.symbol)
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

    def once_boards(self):
        """Each live market with a board definition: its sources' values, one line each (a heartbeat when none)."""
        for c in self.chains:
            o = c.oracle
            if o is None or not o.live:
                continue
            if not getattr(o, 'board', None):
                o.feed_value(None)        # a heartbeat: no definition, nothing to read for it
                continue
            try:
                if getattr(c, 'weekly', False):
                    import weekly
                    values = weekly.observation(c, self.src, self.log)
                else:
                    values = self.src.read_market(o.board, log=self.log)
                o.feed_values(values)
            except Exception as error:  # noqa: BLE001
                self.log('index-feed-error', market=c.symbol, error=repr(error)[:200])
                continue
            moved = {k: v for k, v in values.items() if self.last.get((c.symbol, k)) != v}
            for k, v in moved.items():
                self.last[(c.symbol, k)] = v
            if moved:
                self.log('index-feed', market=c.symbol, source=self.src.name, values={k: v[0] for k, v in moved.items()},
                         decimals=DECIMALS, sources=len(values))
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
    if len(sys.argv) == 3 and sys.argv[1] == 'read-board':
        # What a board definition's sources give now (no chain): python3 index_feed.py read-board FILE
        src = BoardSource()
        b = src.board(sys.argv[2])
        for key, (value, ts) in sorted(src.read_market(sys.argv[2], log=lambda e, **f: print(json.dumps(dict(event=e, **f)))).items()):
            print(json.dumps(dict(product=b['product'], key=key, value=value, decimals=DECIMALS,
                                  display=str(Decimal(value).scaleb(-DECIMALS)), sourceTs=ts,
                                  sourceAgeS=int(time.time()) - ts if ts else None)))
        return
    if len(sys.argv) != 3 or sys.argv[1] != 'read':
        raise SystemExit(__doc__)
    src = source(sys.argv[2])
    for symbol, (value, ts) in sorted(src.read().items()):
        print(json.dumps(dict(symbol=symbol, value=value, decimals=DECIMALS, display=str(Decimal(value).scaleb(-DECIMALS)),
                              sourceTs=ts, sourceAgeS=int(time.time()) - ts if ts else None)))


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    main()
