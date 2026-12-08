#!/usr/bin/env python3
"""The worm runtime's reference and tools (tensor/worm/README.md). Pure Python, no packages.

  worm.py house0 OUT.model                 write house worm #0 (the protocol's first tenant; weights below)
  worm.py cases OUT.views                  the known-answer views (TC/worm-view/v2 records)
  worm.py check MODEL VIEWS GPU_OUT        compare `worm kat MODEL VIEWS GPU_OUT` with this reference
  worm.py show MODEL                       the model's header, ops and hash
  worm.py attack                           host check: security finding 1's 1-lot pairs move no house quote past the mark

The model is not consensus (maker-slots amendment A2): the GPU and this reference may differ in the last
bits. `check` therefore compares the head's raw outputs within a tolerance and the quantized quotes
exactly, except quotes whose rounding falls within the tolerance of a half tick or half lot, which it
counts apart ("boundary") instead of failing.
"""
import hashlib
import json
import math
import struct
import sys

NIL = 0xFFFFFFFF
VIEW_VERSION = 2                             # TC/worm-view/v2: v1 and the oracle mark (tick, pad, n, position)
VIEW_FMT = '<5Q8I2I2q' + '4I' * 32 + '2I2Q'  # core_b_worm_view.cuh View; 632 bytes
VIEW_BYTES = struct.calcsize(VIEW_FMT)
assert VIEW_BYTES == 632
HEAD_FMT = '<8s4I2fI5IQ'                     # worm.cu FileHead; 64 bytes
OP_FMT = '<6I2Q2f'                           # worm.cu FileOp; 48 bytes
assert struct.calcsize(HEAD_FMT) == 64 and struct.calcsize(OP_FMT) == 48
OP_LINEAR, OP_RMSNORM, OP_RESIDUAL, OP_HEAD = 1, 2, 3, 4
HEAD_OUT, FEATURES = 33, 16
MAILBOX_FMT = '<4Q2B6x' + 'HHI' * 16 + '32s'  # worm.cu Mailbox; 200 bytes
assert struct.calcsize(MAILBOX_FMT) == 200


def f16(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


# ---- views ----
def view(best_bid=NIL, best_ask=NIL, bids=(), asks=(), own_net=0, valid=1, seq=2, executed=0, owner=0, mark=NIL,
         mark_n=0, mark_position=0, own_collateral=0):
    """A view record. bids/asks: [(tick, lots, orders, own_lots)] from the touch outward; mark: the market's oracle
    mark tick (NIL: none)."""
    def levels(rows):
        rows = list(rows)[:16]
        return [x for r in rows for x in r] + [NIL, 0, 0, 0] * (16 - len(rows))
    return dict(seq=seq, publications=0, executed=executed, applied_position=0, time_ns=0, version=VIEW_VERSION,
                valid=valid, tries=1, bank=0, market=1, owner=owner, live=0, truncated=0, best_bid=best_bid,
                best_ask=best_ask, own_net=own_net, own_collateral=own_collateral, bids=levels(bids), asks=levels(asks), mark=mark,
                mark_n=mark_n, mark_position=mark_position)


def pack_view(v):
    return struct.pack(VIEW_FMT, v['seq'], v['publications'], v['executed'], v['applied_position'], v['time_ns'],
                       v['version'], v['valid'], v['tries'], v['bank'], v['market'], v['owner'], v['live'],
                       v['truncated'], v['best_bid'], v['best_ask'], v['own_net'], v['own_collateral'],
                       *v['bids'], *v['asks'], v.get('mark', NIL), 0, v.get('mark_n', 0), v.get('mark_position', 0))


def unpack_view(raw):
    f = struct.unpack(VIEW_FMT, raw)
    keys = ('seq', 'publications', 'executed', 'applied_position', 'time_ns', 'version', 'valid', 'tries', 'bank',
            'market', 'owner', 'live', 'truncated', 'best_bid', 'best_ask', 'own_net', 'own_collateral')
    v = dict(zip(keys, f[:17]))
    v['bids'], v['asks'] = list(f[17:17 + 64]), list(f[17 + 64:17 + 128])
    v['mark'], _, v['mark_n'], v['mark_position'] = f[17 + 128:]
    return v


# ---- the model file ----
def write_model(path, ops, blob, cols=64, levels=8, tick_scale=1.0, size_scale=1.0, anchor=NIL):
    head = struct.pack(HEAD_FMT, b'AMWORM01', len(ops), 32, cols, levels, tick_scale, size_scale, anchor,
                       0, 0, 0, 0, 0, len(blob))
    body = b''.join(struct.pack(OP_FMT, o['type'], o['in'], o['out'], o.get('act', 0), o.get('src', 0), 0,
                                o.get('w', 0), o.get('b', 0), o.get('lo', 0.0), o.get('hi', 0.0)) for o in ops)
    data = head + body + bytes(blob)
    with open(path, 'wb') as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read_model(path):
    data = open(path, 'rb').read()
    h = struct.unpack(HEAD_FMT, data[:64])
    magic, nops, rows, cols, levels, ts, ss, anchor = h[:8]
    assert magic == b'AMWORM01' and rows == 32
    ops = []
    for i in range(nops):
        t, i_, o_, act, src, _, w, b, lo, hi = struct.unpack(OP_FMT, data[64 + 48 * i:112 + 48 * i])
        ops.append(dict(type=t, **{'in': i_}, out=o_, act=act, src=src, w=w, b=b, lo=lo, hi=hi))
    blob = data[64 + 48 * nops:]
    return dict(cols=cols, levels=levels, tick_scale=ts, size_scale=ss, anchor=anchor, ops=ops, blob=blob,
                hash=hashlib.sha256(data).hexdigest())


def halfs(blob, offset, n):
    return list(struct.unpack_from(f'<{n}e', blob, offset))


class Blob:
    def __init__(self):
        self.data = bytearray()

    def put(self, values):
        at = len(self.data)
        self.data += struct.pack(f'<{len(values)}e', *values)
        return at


# ---- the runtime, in reference form (worm.cu k_features, k_mma/k_epi, k_rmsnorm, k_residual, k_head) ----
def outside_touch(v):
    """The first level from the touch outward holding lots not of the slot's owner, a side (worm.cu k_features)."""
    def first(levels):
        for l in range(16):
            tick, lots, _, own = levels[4 * l:4 * l + 4]
            if tick != NIL and lots > own:
                return tick
        return NIL
    return first(v['bids']), first(v['asks'])


def view_mark(v):
    """The view's oracle mark as a tick (held to the grid's top), or NIL (worm.cu k_features)."""
    mark = v.get('mark', NIL)
    return mark if mark < 1024 or mark == NIL else 1023


ANCHOR_TICKS = 1   # worm.cuh ANCHOR_TICKS: the outside mid moves R at most this far from the mark (quantize's least d)


def reference_of(v, anchor):
    """(reference tick or -1, mid, spread): the outside mid when two-sided, held to within ANCHOR_TICKS of the view's
    oracle mark when it has one (security finding 1, 8 December 2026); else the mark (decided 3 December 2026: the
    guard's reference too, crates/tensor-gpu/worm/worm.cuh reference), else the model's anchor. mid and spread (the
    model's inputs) stay the book's. With no mark the guard's R is absent: these quotes never rest."""
    ob, oa = outside_touch(v)
    mark = view_mark(v)
    if ob != NIL and oa != NIL:
        ref = (ob + oa) // 2
        if mark != NIL:
            ref = min(max(ref, mark - ANCHOR_TICKS), min(mark + ANCHOR_TICKS, 1023))
        return ref, 0.5 * (ob + oa), float(oa - ob)
    if mark != NIL:
        return mark, float(mark), 64.0
    if anchor != NIL:
        return anchor, float(anchor), 64.0
    return -1, 0.0, 64.0


def features(v, cols, anchor):
    _, mid, spread = reference_of(v, anchor)
    ob, oa = outside_touch(v)
    b, a = ob != NIL, oa != NIL
    lb = float(sum(v['bids'][4 * l + 1] for l in range(16)))
    la = float(sum(v['asks'][4 * l + 1] for l in range(16)))
    X = []
    for r in range(32):
        side, l = r >= 16, r & 15
        tick, lots, orders, own = (v['asks'] if side else v['bids'])[4 * l:4 * l + 4]
        present = tick != NIL
        row = [0.0] * cols
        row[0] = 0.0 if side else 1.0
        row[1] = 1.0 if side else 0.0
        row[2] = 1.0 if present else 0.0
        row[3] = (tick - mid) / 32.0 if present else 0.0
        row[4] = math.log1p(lots) / 8.0 if present else 0.0
        row[5] = math.log1p(orders) / 4.0 if present else 0.0
        row[6] = math.log1p(own) / 8.0 if present else 0.0
        row[7] = l / 16.0
        row[8] = min(8.0, max(-8.0, v['own_net'] / 1000.0))
        row[9] = spread / 32.0
        row[10] = mid / 1024.0
        row[11] = 1.0 if b else 0.0
        row[12] = 1.0 if a else 0.0
        row[13] = math.log1p(lb) / 10.0
        row[14] = math.log1p(la) / 10.0
        row[15] = (lb - la) / (lb + la + 1.0)
        X.append([f16(f32(x)) for x in row])
    return X


def forward(md, X):
    blob, M = md['blob'], 32
    outs, x = [], X
    o = None
    for op in md['ops']:
        t, K, N = op['type'], op['in'], op['out']
        if t == OP_LINEAR:
            W = halfs(blob, op['w'], K * N)
            B = halfs(blob, op['b'], N)
            y = []
            for r in range(M):
                xr = x[r]
                row = []
                for c in range(N):
                    s = 0.0
                    for k in range(K):
                        if xr[k]:
                            s += xr[k] * W[k * N + c]
                    s = f32(s) + B[c]
                    if op['act']:
                        s = max(s, 0.0)
                    row.append(f16(s))
                y.append(row)
            x = y
        elif t == OP_RMSNORM:
            g = halfs(blob, op['w'], K)
            y = []
            for r in range(M):
                s = sum(e * e for e in x[r])
                inv = 1.0 / math.sqrt(f32(s) / K + 1e-5)
                y.append([f16(x[r][c] * inv * g[c]) for c in range(K)])
            x = y
        elif t == OP_RESIDUAL:
            src = outs[op['src']]
            x = [[f16(min(max(x[r][c] + src[r][c], op['lo']), op['hi'])) for c in range(K)] for r in range(M)]
        elif t == OP_HEAD:
            W = halfs(blob, op['w'], K * HEAD_OUT)
            B = halfs(blob, op['b'], HEAD_OUT)
            mean = [f32(sum(x[r][c] for r in range(M))) / M for c in range(K)]
            o = [f32(sum(mean[c] * W[c * HEAD_OUT + j] for c in range(K))) + B[j] for j in range(HEAD_OUT)]
        outs.append(x)
    return o


def quantize(md, o, ref):
    withdraw = ref < 0 or o[32] > 0.0
    bids, asks, near = [], [], []
    for side in range(2):
        for l in range(8):
            q = (0, 0)
            if l < md['levels'] and not withdraw:
                off, sz = o[side * 16 + 2 * l], o[side * 16 + 2 * l + 1]
                a = abs(off) * md['tick_scale']
                d = max(1, round(a))           # Python round: half to even, as rintf
                price = ref + d if side else ref - d
                lots_x = max(0.0, sz) * md['size_scale']
                lots = round(lots_x)
                near.append(min(abs(a - math.floor(a) - 0.5), abs(lots_x - math.floor(lots_x) - 0.5)))
                if 0 <= price <= 1023 and lots >= 1:
                    q = (price, lots)
            (asks if side else bids).append(q)
    return dict(withdraw=withdraw, bids=bids, asks=asks, near=min(near) if near else 1.0)


# ---- house worm #0 ----
# The protocol's first tenant: a ladder of `levels` quotes a side around the reference (the market's oracle mark, which
# the runtime puts in place of the anchor tick, moved at most a tick by a two-sided outside book; the anchor or the bare
# outside mid only with no mark, and then the guard withdraws every quote), level l at l + 1 ticks, size 10 (l + 1) lots, leaning against
# inventory: each 50 lots held long move every bid one tick further out and take 2% off each bid's size per 10
# lots (none left at 500 long); the same on the asks when short. Written as a declared op list with exact
# weights (no training): linear+ReLU 64->64 (relu(inv), relu(-inv), 1), two identity linears 64->64, head.
# The owner may replace it by any model of the menu with one activation.
UNIT_LOTS, LIMIT_LOTS, BASE_SIZE = 50, 500, 10


def house0(path, anchor=512):
    bl = Blob()
    cols = 64
    W1 = [0.0] * (cols * 64)
    W1[8 * 64 + 0] = 1.0       # h0 = relu(c8)       (c8 = inventory / 1000)
    W1[8 * 64 + 1] = -1.0      # h1 = relu(-c8)
    W1[0 * 64 + 2] = 1.0       # h2 = relu(c0 + c1) = 1 on every row
    W1[1 * 64 + 2] = 1.0
    eye = [1.0 if k == c else 0.0 for k in range(64) for c in range(64)]
    zero = [0.0] * 64
    H = [0.0] * (64 * 64)      # H[c * 64 + j], j < HEAD_OUT
    k_off = 1000.0 / UNIT_LOTS
    for l in range(8):
        size = BASE_SIZE * (l + 1)
        k_size = size * 1000.0 / LIMIT_LOTS
        # bids: offset (l + 1) + inv/UNIT when long; size shrinks when long
        H[2 * 64 + 2 * l] = l + 1.0
        H[0 * 64 + 2 * l] = k_off
        H[2 * 64 + 2 * l + 1] = float(size)
        H[0 * 64 + 2 * l + 1] = -k_size
        # asks: the same against short inventory
        H[2 * 64 + 16 + 2 * l] = l + 1.0
        H[1 * 64 + 16 + 2 * l] = k_off
        H[2 * 64 + 16 + 2 * l + 1] = float(size)
        H[1 * 64 + 16 + 2 * l + 1] = -k_size
    H[2 * 64 + 32] = -1.0      # never withdraw on its own (the runtime withdraws with no reference)
    # Row-major W[in][out]: H[c * 33 + j]
    Hrm = [0.0] * (64 * HEAD_OUT)
    for c in range(64):
        for j in range(HEAD_OUT):
            Hrm[c * HEAD_OUT + j] = H[c * 64 + j] if j < 64 else 0.0
    ops = [dict(type=OP_LINEAR, **{'in': 64}, out=64, act=1, w=bl.put(W1), b=bl.put(zero)),
           dict(type=OP_LINEAR, **{'in': 64}, out=64, act=1, w=bl.put(eye), b=bl.put(zero)),
           dict(type=OP_LINEAR, **{'in': 64}, out=64, act=0, w=bl.put(eye), b=bl.put(zero)),
           dict(type=OP_HEAD, **{'in': 64}, out=HEAD_OUT, w=bl.put(Hrm), b=bl.put([0.0] * HEAD_OUT))]
    return write_model(path, ops, bl.data, cols=cols, levels=8, tick_scale=1.0, size_scale=1.0, anchor=anchor)


def house0_policy(v, anchor=512):
    """House worm #0 written plainly: what its weights compute (the known answer, not the reference)."""
    ref, _, _ = reference_of(v, anchor)
    if ref < 0:
        return dict(withdraw=True, bids=[(0, 0)] * 8, asks=[(0, 0)] * 8)
    inv = f16(min(8.0, max(-8.0, v['own_net'] / 1000.0))) * 1000.0
    out = dict(withdraw=False, bids=[], asks=[])
    for side, lean in (('bids', max(0.0, inv)), ('asks', max(0.0, -inv))):
        for l in range(8):
            d = max(1, round(l + 1 + lean / UNIT_LOTS))
            price = ref + d if side == 'asks' else ref - d
            lots = round(max(0.0, BASE_SIZE * (l + 1) * (1 - lean / LIMIT_LOTS)))
            out[side].append((price, lots) if 0 <= price <= 1023 and lots >= 1 else (0, 0))
    return out


def kat_cases():
    two = [(500 - l, 10 + 3 * l, 1 + l % 3, 0) for l in range(16)]
    two_a = [(503 + l, 12 + 2 * l, 1 + l % 2, 0) for l in range(16)]
    cases = [
        ('two-sided, flat', view(500, 503, two, two_a, own_net=0, seq=2)),
        ('long 123', view(500, 503, two, two_a, own_net=123, seq=4)),
        ('long 777 (bid sizes gone)', view(500, 503, two, two_a, own_net=777, seq=6)),
        ('short 456', view(500, 503, two, two_a, own_net=-456, seq=8)),
        ('empty book: the anchor', view(seq=10)),
        ('bids only: the anchor', view(500, NIL, two, (), seq=12)),
        ('wide spread 60', view(470, 530, two, two_a, own_net=-30, seq=14)),
        ('touching the top of the range', view(1015, 1018, [(1015, 5, 1, 0)], [(1018, 5, 1, 0)], own_net=0, seq=16)),
        ('near the bottom, long', view(3, 6, [(3, 5, 1, 0)], [(6, 5, 1, 0)], own_net=260, seq=18)),
        ('invalid view (torn): mailbox unchanged', view(500, 503, two, two_a, valid=0, seq=20)),
        ('own quotes resting', view(500, 503, [(500, 30, 2, 10)] + two[1:], [(503, 30, 2, 10)] + two_a[1:], own_net=40, seq=22)),
        # The oracle mark (TC/worm-view/v2): in place of the anchor while the book is not two-sided, never over a
        # two-sided outside book. The cases above carry no mark, so their outputs are as before.
        ('empty book: the mark', view(seq=24, mark=600, mark_n=7, mark_position=40)),
        ('empty book: the mark, long 260', view(seq=26, own_net=260, mark=300, mark_n=8, mark_position=41)),
        ('asks only: the mark, short 140', view(NIL, 503, (), two_a, own_net=-140, seq=28, mark=480, mark_n=9)),
        ('two-sided far below the mark: R held at mark - 1', view(500, 503, two, two_a, seq=30, mark=700, mark_n=10)),
        ('only its own quotes: the mark', view(599, 601, [(599, 10, 1, 10)], [(601, 10, 1, 10)], seq=32, mark=600,
                                               mark_n=11)),
        ('the mark at the grid top', view(seq=34, mark=1023, mark_n=12)),
        ('the mark at the grid bottom, short 60', view(seq=36, own_net=-60, mark=0, mark_n=13)),
    ]
    # Security finding 1 (8 December 2026): 1-lot outside orders far from the mark move R at most a tick from it.
    cases += [(name, v) for name, v, _ in attack_cases(seq=38)]
    return cases


GUARD_BAND = 64   # the production guard's band (service/house_worm.py Guard.band, TC_TERM_WORM_SLOTS)


def attack_cases(seq=2, mark=300):
    """Security finding 1 (the security review): account X rests a 1-lot bid and ask far from the mark,
    the house follows, Y trades against it, X moves the pair to the other side, Y trades back. (name, view, phase): phase
    'up' (the pair above the mark: Y sells to the house) or 'down' (below: Y buys from it), the house flat, long or short."""
    def pair(bid):
        return view(bid, bid + 2, [(bid, 1, 1, 0)], [(bid + 2, 1, 1, 0)], seq=seq, mark=mark, mark_n=20, mark_position=50)
    out = []
    for name, bid, net, phase in (('1-lot pair 400 above the mark, flat', mark + 400, 0, 'up'),
                                  ('1-lot pair 400 above the mark, short 360', mark + 400, -360, 'up'),
                                  ('1-lot pair 260 below the mark, flat', mark - 262, 0, 'down'),
                                  ('1-lot pair 260 below the mark, long 360', mark - 262, 360, 'down'),
                                  ('1-lot pair just above the mark (R mark + 1)', mark + 2, 0, 'up'),
                                  ('1-lot pair just below the mark (R mark - 1)', mark - 4, 0, 'down')):
        v = pair(bid)
        v['own_net'], v['seq'] = net, seq
        out.append(('attack: ' + name, v, phase))
        seq += 2
    return out


def attack_check(mark=300, band=GUARD_BAND):
    """The attack cases through house worm #0 (house0_policy, what its weights compute): every quote within mark +- band,
    no bid above the mark, no ask below it, so Y's round trip (sell at the house's best bid while the pair is above, buy
    back at its best ask once the pair is below) never gains against the house. A list of failures (empty: passed)."""
    fails, best = [], {}
    for name, v, phase in attack_cases(mark=mark):
        p = house0_policy(v)
        bids = [q for q, _ in p['bids'] if _]
        asks = [q for q, _ in p['asks'] if _]
        if p['withdraw'] or not bids or not asks:
            fails.append(dict(case=name, why='no two-sided ladder', policy=p))
            continue
        if any(abs(q - mark) > band for q in bids + asks):
            fails.append(dict(case=name, why=f'a quote beyond mark +- {band}', bids=bids, asks=asks))
        if max(bids) > mark or min(asks) < mark:
            fails.append(dict(case=name, why='bid above or ask below the mark', best_bid=max(bids), best_ask=min(asks)))
        key = 'sell' if phase == 'up' else 'buy'
        price = max(bids) if key == 'sell' else min(asks)
        best[key] = max(best.get(key, price), price) if key == 'sell' else min(best.get(key, price), price)
    if best.get('sell', 0) - best.get('buy', 0) > 0:
        fails.append(dict(why='a round trip gains against the house', sells_at=best['sell'], buys_at=best['buy']))
    return fails


def check(model_path, views_path, gpu_path, tol=2e-2):
    md = read_model(model_path)
    raw = open(views_path, 'rb').read()
    views = [unpack_view(raw[i:i + VIEW_BYTES]) for i in range(0, len(raw), VIEW_BYTES)]
    gpu = open(gpu_path, 'rb').read()
    rec = 4 * HEAD_OUT + 200
    assert len(gpu) == rec * len(views), (len(gpu), rec, len(views))
    report = dict(model=md['hash'], cases=len(views), raw_max_err=0.0, quotes_equal=0, quotes_differ=0, boundary=0,
                  unchanged_when_invalid=0, failures=[])
    house = md['hash'] == HOUSE0_HASH.get('hash')
    last_seq = 0
    for i, v in enumerate(views):
        g_raw = struct.unpack_from(f'<{HEAD_OUT}f', gpu, i * rec)
        mb = struct.unpack_from(MAILBOX_FMT, gpu, i * rec + 4 * HEAD_OUT)
        seq, model, pos, _, withdraw, levels = mb[:6]
        quotes = [(mb[6 + 3 * k], mb[8 + 3 * k]) for k in range(16)]
        if not v['valid']:
            ok = seq == last_seq
            report['unchanged_when_invalid'] += ok
            if not ok:
                report['failures'].append(dict(case=i, why='mailbox changed on an invalid view'))
            continue
        last_seq = seq
        ref, _, _ = reference_of(v, md['anchor'])
        o = forward(md, features(v, md['cols'], md['anchor']))
        err = max(abs(a - b) / (1 + abs(b)) for a, b in zip(g_raw, o))
        report['raw_max_err'] = max(report['raw_max_err'], err)
        q = quantize(md, o, ref)
        want = q['bids'] + q['asks']
        same = bool(withdraw) == q['withdraw'] and (q['withdraw'] or quotes == want)
        if house:
            p = house0_policy(v, md['anchor'])
            if p['bids'] + p['asks'] != want and not q['withdraw']:
                report['failures'].append(dict(case=i, why='reference differs from the house policy', ref=want, policy=p['bids'] + p['asks']))
        if same:
            report['quotes_equal'] += 1
        elif q['near'] < tol * 4:
            report['boundary'] += 1
        else:
            report['quotes_differ'] += 1
            report['failures'].append(dict(case=i, gpu=quotes, reference=want, withdraw=[withdraw, q['withdraw']]))
        if err > tol:
            report['failures'].append(dict(case=i, why='raw output beyond tolerance', err=err))
    report['passed'] = not report['failures']
    return report


HOUSE0_HASH = {}


def reoffer_cases():
    """worm.cu k_head's re-offer rule through one slot, house worm #0 on an empty book at the mark 300 (its output never
    changes): (name, view, whether the mailbox gets a new output). The same output is published again only when some
    of its lots do not rest and the owner's collateral rose above the lowest it was since the last publish."""
    ladder_b = [(299 - l, 10 * (l + 1), 1, 10 * (l + 1)) for l in range(8)]
    ladder_a = [(301 + l, 10 * (l + 1), 1, 10 * (l + 1)) for l in range(8)]
    def v(collateral, bids=(), asks=()):
        return view(bids[0][0] if bids else NIL, asks[0][0] if asks else NIL, bids, asks, mark=300, mark_n=1,
                    mark_position=1, own_collateral=collateral)
    return [
        ('the first output', v(0), True),
        ('the same output, collateral the same: nothing', v(0), False),
        ('the credit line came: collateral rose, nothing rests: re-offered', v(5_000_000_000), True),
        ('the same collateral again: nothing', v(5_000_000_000), False),
        ('collateral fell: nothing (the floor drops)', v(4_000_000_000), False),
        ('collateral rose above the floor, still below the publish: re-offered', v(4_500_000_000), True),
        ('the whole ladder rests, collateral rose: nothing', v(9_000_000_000, ladder_b, ladder_a), False),
        ('two asks missing, collateral rose: re-offered', v(9_500_000_000, ladder_b, ladder_a[:6]), True),
        ('two asks missing, collateral the same: nothing', v(9_500_000_000, ladder_b, ladder_a[:6]), False),
    ]


def reoffer_check(gpu_path):
    cases = reoffer_cases()
    gpu = open(gpu_path, 'rb').read()
    rec = 4 * HEAD_OUT + 200
    assert len(gpu) == rec * len(cases), (len(gpu), rec, len(cases))
    last, failures = 0, []
    for i, (name, _, want) in enumerate(cases):
        mb = struct.unpack_from(MAILBOX_FMT, gpu, i * rec + 4 * HEAD_OUT)
        got = mb[0] != last
        last = mb[0]
        if got != want:
            failures.append(dict(case=i, name=name, published=got, expected=want))
    return dict(cases=len(cases), failures=failures, passed=not failures)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    if cmd == 'house0':
        print(json.dumps(dict(house0=argv[2], sha256=house0(argv[2]))))
    elif cmd == 'cases':
        with open(argv[2], 'wb') as f:
            for name, v in kat_cases():
                f.write(pack_view(v))
        print(json.dumps(dict(cases=[n for n, _ in kat_cases()])))
    elif cmd == 'check':
        if len(argv) > 5 and argv[5] == '--house':
            HOUSE0_HASH['hash'] = read_model(argv[2])['hash']
        r = check(argv[2], argv[3], argv[4])
        print(json.dumps(r))
        return 0 if r['passed'] else 1
    elif cmd == 'reoffer-cases':
        with open(argv[2], 'wb') as f:
            for _, v, _ in reoffer_cases():
                f.write(pack_view(v))
        print(json.dumps(dict(cases=[n for n, _, _ in reoffer_cases()])))
    elif cmd == 'reoffer-check':
        r = reoffer_check(argv[2])
        print(json.dumps(r))
        return 0 if r['passed'] else 1
    elif cmd == 'attack':
        fails = attack_check()
        print(json.dumps(dict(attack_cases=len(attack_cases()), failures=fails, passed=not fails)))
        return 0 if not fails else 1
    elif cmd == 'show':
        md = read_model(argv[2])
        md.pop('blob')
        print(json.dumps(md))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
