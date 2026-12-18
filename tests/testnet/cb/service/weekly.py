"""AMBA weekly futures. The term manifest owns the contract and history. The gateway
keeps its listing observation alongside it so an interrupted handover retries identically."""
import json
from datetime import datetime, timezone

import index_feed as IF
import oracle_gateway as OG

DAY = 86400
WEEK = 7 * DAY
TILE = DAY // 5
BASE = 50_000_000
VPT = (4 * BASE + 511) // 1023


def first_expiry(now):
    earliest = now + 4 * DAY
    return earliest + (DAY + 8 * 3600 - earliest) % WEEK


def label(expiry):
    return datetime.fromtimestamp(expiry, timezone.utc).strftime('AMBA wk %d %b')


def reference(c, week, expiry=None):
    """Persist the exact volume and notional used to size this week's lot tick."""
    path = c.root / f'week-{week}.json'
    if path.exists():
        return json.loads(path.read_bytes())
    spot = c.hub.chain(5)
    if not spot or not spot.term or not spot.term.open:
        return None
    now = OG.log_time(c.oracle.d)
    end = expiry - WEEK if expiry else now
    row = IF.local_spot(dict(c.spot_source, window_s=DAY), c.hub.spot_gateway, end=end)
    lots, quote = row['lots'], row['quote']
    if not lots:
        return None
    divisor = lots * 1023
    k = min(2_000_000, max(1, (8 * quote + divisor) // (2 * divisor)))
    result = dict(contract=dict(week_number=week, expiry_ts=expiry or first_expiry(now), terms=[0, VPT, k]),
                  lot_atoms=(2 * quote + lots) // (2 * lots), lots=lots, quote=quote, listed=now)
    OG.durable_replace(path, json.dumps(result).encode(), 0o644)
    return result


def select(c, contract):
    week = contract['week_number']
    ref = json.loads((c.root / f'week-{week}.json').read_bytes())
    if ref['contract'] != contract:
        raise ValueError('weekly listing observation differs from the signed contract')
    c.terms = contract['terms']
    c.oracle.d.update(week=week, terms=c.terms, expiry=contract['expiry_ts'], lot_atoms=ref['lot_atoms'],
                      listed=ref['listed'])
    if week == 1:
        c.oracle.d['t0'] = ref['listed']
        # Keep the actual genesis inputs after the first spot observation.
        path = c.oracle.dir / 'amba-weekly.json'
        if json.loads(path.read_bytes()) != c.oracle.d:
            OG.durable_replace(path, json.dumps(c.oracle.d).encode(), 0o644)


def propose(c):
    t = c.term
    b = t.market.book
    if b.phase != 2 or b.credit_limit or b.short_d or b.short_r or b.orders or any(r[0] for r in b.rows):
        return False
    if c.transfer_upgrade(t.manifest):
        # A term end signs one transition. Finish the registry upgrade first.
        c.rollover_wanted.set()
        return False
    active = t.manifest['relist']
    next_week = reference(c, active['week_number'] + 1, active['expiry_ts'] + WEEK)
    if not next_week:
        return False
    settled = c.root / f"week-{active['week_number']}-settled.json"
    if not settled.exists():
        # Recovery can learn Final from a certified export after missing its
        # reply. Use the oracle's agreed settlement timestamp in that case.
        services = [s for s in c.oracle.services() if s and s.get('expiry') == active['expiry_ts']
                    and (s.get('period') or {}).get('status') == 'settled']
        times = {s['period']['settledTs'] for s in services}
        if len(times) != 1:
            return False
        OG.durable_replace(settled, json.dumps(times.pop()).encode(), 0o644)
    path = t.directory / 'next-week.json'
    OG.durable_replace(path, json.dumps(next_week['contract']).encode(), 0o644)
    return True


def in_gap(c, now):
    return now >= c.oracle.d['expiry'] or bool(c.term and c.term.market.book.phase)


def fields(c):
    if not getattr(c, 'weekly', False):
        return {}
    d = c.oracle.d
    expiry = d['expiry']
    now = OG.log_time(d)
    manifest = c.weekly_manifest
    gap = in_gap(c, now)
    history = []
    for w in (manifest or {}).get('past_weeks', []):
        end = w['expiry_ts']
        lo, vpt, k = w['terms']
        history.append(dict(week=w['week_number'], label=label(end), expiryTs=end, lo=lo, vpt=vpt, k=k,
                            settlementValue=w['settlement']['value'] / 1_000_000, settledAt=w['settledAt']))
    return dict(kind='futures', schedule='weekly', week=d.get('week', 1), label=label(expiry), expiryTs=expiry,
                nextListsAt=max(expiry + c.challenge_s + 1, now) if gap else None, settlingGap=gap, pastWeeks=history)


def observation(c, source, log):
    """Keep the listing head at the same day VWAP as the signed terms until Heads lists.
    At expiry only heartbeats advance the oracle until the successor is signed."""
    o = c.oracle
    d = o.d
    if not c.term or not c.term.open or 'lot_atoms' not in d:
        return {}
    now = OG.log_time(d)
    if now >= d['expiry']:
        return {}
    status = (o.services() or [None])[0] or {}
    if status.get('expiry') != d['expiry'] or (status.get('period') or {}).get('status') != 'live':
        return {c.spot_key: (d['lot_atoms'], d['listed'])}
    freeze = d['expiry'] - DAY
    if now < freeze:
        return source.read_market(o.board, log=log)
    # Report each completed tile at its fixed instant. During the fifth tile keep
    # submitting its VWAP before the exclusive Heads claim deadline.
    boundary = freeze + (now - freeze) // TILE * TILE
    accepted = (status.get('feed') or {}).get('headSourceTs') or 0
    # A poll can miss the boundary or an earlier claim can still be open.
    # Keep each completed tile available until its source time is on the head.
    due = next((freeze + i * TILE for i in range(1, 5)
                if accepted < freeze + i * TILE <= boundary), None)
    if due is not None:
        bounds = dict(end=due)
    elif boundary == d['expiry'] - TILE:
        bounds = dict(start=boundary, end=now + 1)
    else:
        bounds = dict(end=boundary)
    sample = IF.spot_sample(IF.local_spot(c.spot_source, c.hub.spot_gateway, **bounds))
    return {c.spot_key: sample} if sample else {}


def settlement_value(c):
    """Re-read the five completed tiles at their cutoffs before forwarding a payout.
    Heads admits only pre-expiry commits. A last-second fill or a reporter outage must
    not turn a missed sample into a different payout."""
    expiry = c.oracle.d['expiry']
    levels = []
    for tile in range(1, 6):
        end = expiry - DAY + tile * TILE
        sample = IF.spot_sample(IF.local_spot(c.spot_source, c.hub.spot_gateway, end=end))
        if sample is None:
            raise ValueError('weekly settlement has no qualifying spot price')
        levels.append(sample[0])
    anchor = c.oracle.d['lot_atoms']
    delta = sorted(levels)[2] - anchor
    ppm = (abs(delta) * 1_000_000 // anchor) * (1 if delta >= 0 else -1)
    return min(1023 * VPT, max(0, BASE + BASE * ppm // 1_000_000))
