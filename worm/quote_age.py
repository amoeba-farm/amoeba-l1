#!/usr/bin/env python3
"""quote_age.py LEDGER [FROM_MS TO_MS]: the worm's quote age on chain, from a service.py term ledger
(markets/<SYM>/terms/<n>/ledger.jsonl). For every WORM row (kind 13) committed in the window: the state it
was computed on is its body's state_position (the view's executed position, committed or proposed). Its age
is the gap between that position's commit reply and the WORM's own, both on the gateway's clock (reply
arrival, 1 ms), and its lag in stream positions. A section computed on the proposed state can be committed
before that state's own reply reaches the gateway, so ages can be zero or negative. Prints one JSON line.
Harness only."""
import bisect
import json
import struct
import sys

WORM_KIND, HEAD_BYTES = 13, 104       # crates/tensor-gpu/worm/worm.cuh


def rows(path):
    out = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('position') is not None:
            out.append(r)
    out.sort(key=lambda r: r['position'])
    return out


def summary(values):
    if not values:
        return None
    v = sorted(values)
    return dict(n=len(v), mean=round(sum(v) / len(v), 2), p50=v[len(v) // 2], p90=v[int(len(v) * 0.9)],
                max=v[-1], min=v[0])


def measure(path, lo=None, hi=None):
    ledger = rows(path)
    positions = [r['position'] for r in ledger]
    ages, lags, missing = [], [], 0
    for r in ledger:
        if lo is not None and not lo <= r['ms'] <= hi:
            continue
        b = bytes.fromhex(r['request'])
        if len(b) < HEAD_BYTES + 20 or struct.unpack_from('<I', b, 64)[0] != WORM_KIND:
            continue
        state = struct.unpack_from('<Q', b, HEAD_BYTES + 12)[0]
        i = bisect.bisect_right(positions, state) - 1      # the last committed row at or before the state
        if i < 0:
            missing += 1
            continue
        ages.append(r['ms'] - ledger[i]['ms'])
        lags.append(r['position'] - state)
    return dict(quote_age_ms=summary(ages), position_lag=summary(lags), no_state_row=missing)


if __name__ == '__main__':
    a = sys.argv[1:]
    print(json.dumps(measure(a[0], *(int(x) for x in a[1:3])) if len(a) >= 3 else measure(a[0])))
