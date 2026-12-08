#!/usr/bin/env python3
"""dryrun.py STATE_DIR [SECONDS] [--no-worm] [--rtt N] [--move S]: the house worm on chain through a running service.py (one market),
measured (tensor/release/docs/worm.md). Places an outside bid and ask, moves the outside ask
every S (0.5) s for SECONDS (the reference moves, the worm re-quotes), then times N (400) order round trips. Prints one JSON
line: sections placed, guard verdicts (from the gateway's ledger), quote age (the leader's counters over the
window), the leader's natural/forced/superseded section counts, cross-check mismatches, order round trip
p50/p99. Harness only."""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quote_age  # noqa: E402

HTTP = 'http://127.0.0.1:4590'
state = Path(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('-') else 60.0
worm = '--no-worm' not in sys.argv
move_s = float(sys.argv[sys.argv.index('--move') + 1]) if '--move' in sys.argv else 0.5
rtt_n = int(sys.argv[sys.argv.index('--rtt') + 1]) if '--rtt' in sys.argv else 400
market = state / 'markets' / 'RAMX'


def post(path, body):
    req = urllib.request.Request(HTTP + path, data=json.dumps(body).encode(), method='POST')
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=20) as r:
        out = json.loads(r.read())
    return out, (time.monotonic() - t) * 1000


def get(path):
    with urllib.request.urlopen(HTTP + path, timeout=20) as r:
        return json.loads(r.read())


def stats(role=0):
    try:
        return json.loads((market / f'worm-{role}.json').read_text())
    except (OSError, ValueError):
        return {}


def follower_sends():   # sections the followers sent: behind a vote, and of those behind a copy of the last one
    rows = [stats(r) for r in (1, 2, 3)]
    return sum(r.get('appended', 0) for r in rows), sum(r.get('standalone', 0) for r in rows)


def order(owner, side, price, lots):
    return post('/v1/l1/orders', dict(owner=owner, side=side, price=price, lots=lots))


order('alice-test', 'buy', 500, 5)
asks = [order('bob-test', 'sell', 510, 5)[0]['position']]
time.sleep(5)
def ranges():
    m = get('/v1/l1/status')['markets'][0]
    return m['term'], m['committed']['ranges'], m['committed']['rangeCapacity']


s1, t1, r1, f1 = stats(), time.monotonic(), ranges(), follower_sends()
ms1 = int(time.time() * 1000)
moves = 0
while time.monotonic() - t1 < seconds:
    # move the outside ask between 510 and 512: cancel the resting one, place the other
    price = 512 if moves % 2 == 0 else 510
    post('/v1/l1/cancel', dict(owner='bob-test', slot=asks[-1]))
    asks.append(order('bob-test', 'sell', price, 5)[0]['position'])
    moves += 1
    time.sleep(move_s)
time.sleep(3)
s2, r2, f2 = stats(), ranges(), follower_sends()
t2, ms2 = time.monotonic(), int(time.time() * 1000)
rtt = []
for i in range(rtt_n):
    out, ms = order('carol-test', 'buy' if i % 2 else 'sell', 300 if i % 2 else 700, 1)   # rests far away: no fill
    rtt.append(ms)
rtt.sort()
status = get('/v1/l1/status')
cross = status.get('crossCheck') or status['markets'][0].get('crossCheck')
verdicts = (status.get('markets') or [{}])[0].get('worm', {})  # the gateway replay's count of the guard's verdicts


def delta(key):
    return s2.get(key, 0) - s1.get(key, 0)


n = delta('age_count')
ledgers = sorted((market / 'terms').glob('*/ledger.jsonl'), key=lambda p: p.stat().st_mtime)
on_chain = quote_age.measure(ledgers[-1], ms1, ms2) if ledgers else None
out = dict(worm=worm, seconds=seconds, ask_moves=moves,
           sections_in_window=delta('groups'), rows_placed_in_window=delta('rows_placed'),
           refused_by_leader=delta('refused'), duplicates=delta('duplicates'), dropped=delta('dropped'),
           follower_sections_sent=f2[0] - f1[0], of_them_standalone=f2[1] - f1[1],
           superseded=delta('superseded'), placed_at_natural_close=delta('natural'),
           forced_worm_ranges=delta('forced'),
           quote_age_receive_ms_mean=round(delta('age_receive_ns_sum') / n / 1e6, 3) if n else None,
           quote_age_place_ms_mean=round(delta('age_place_ns_sum') / n / 1e6, 3) if n else None,
           leader_wait_ms_mean=round(delta('place_wait_ns_sum') / n / 1e6, 3) if n else None,
           guard_verdicts=verdicts, cross_check=cross, on_chain_quote_age=on_chain,
           ranges_per_s=round((r2[1] - r1[1]) / (t2 - t1), 2) if r1[0] == r2[0] else None,
           range_capacity=r2[2], terms_in_window=r2[0] - r1[0],
           order_rtt_ms_p50=round(rtt[len(rtt) // 2], 2), order_rtt_ms_p99=round(rtt[int(len(rtt) * 0.99)], 2),
           order_rtt_ms_max=round(rtt[-1], 2), rtt_orders=rtt_n, move_s=move_s)
print(json.dumps(out))
