"""Integer reference for zero-floor capped futures in the unified price/FIFO book."""
from functools import lru_cache
import math
from bisect import insort

from oracle import ARITHMETIC_OVERFLOW, CREDIT_OWNER, TICKS, Book, T, COLLATERAL_SHORT, MARKET_CLOSED, CAPACITY  # noqa: F401

# 20-22, not 16-18: TC_CREDIT already uses 16 (CREDIT_OWNER), and the two must compose.
BAD_RANGE, RANGE_BUSY, POOL_SHORT = 20, 21, 22
FULL = (0, T)
G_ENTRIES, G_PER_UNIT, G_ONE = 4096, 512, 1 << 32          # z = -i / 512, i < 4096: z in (-8, 0]
G_TABLE = [round((math.exp(-z * z / 2) / math.sqrt(2 * math.pi) + z * 0.5 * math.erfc(-z / math.sqrt(2))) * G_ONE)
           for z in (-i / G_PER_UNIT for i in range(G_ENTRIES))]


SOLANA_DEFAULT_VOL = 0.40
SOLANA_DEFAULT_SPREAD_BPS = 25  # charged on the gross put + call premium


def sigma_ticks(index_value, vpt, days_to_expiry, vol=SOLANA_DEFAULT_VOL):
    """Annualized index volatility expressed in ticks over the remaining term."""
    return max(1, round(index_value * vol * math.sqrt(days_to_expiry / 365.0) / vpt))


def range_terms(index_value, vpt, days_to_expiry, *, pool=None, sigma=None, spread_bps=SOLANA_DEFAULT_SPREAD_BPS):
    """Initial futures range terms, frozen in the opening and carried into successor terms."""
    return dict(pool=pool, sigma=sigma_ticks(index_value, vpt, days_to_expiry) if sigma is None else sigma,
                spread_bps=spread_bps)


def range_pad(lo, hi):
    if not (type(lo) is int and type(hi) is int and 0 <= lo < hi <= T):
        raise ValueError(f'range endpoints must be integer ticks with 0 <= lo < hi <= {T}')
    return pad_of(lo, hi)


def pad_of(lo, hi):
    return 0 if (lo, hi) == FULL else lo | (T - hi) << 16


def range_of(pad):
    """(lo, hi) of a pad, or None when a field is above T."""
    lo, gap = pad & 0xFFFF, pad >> 16
    return None if lo > T or gap > T else (lo, T - gap)


RG_MAX_CLAIMS = 8
EMPTY = (0, 0)


def width(word):
    lo, hi = range_of(word)
    return hi - lo


def holds_fit(slots, held):
    active = {r for r, n in slots if n}
    reserved = {r for (r, _), q in held.items() if q}
    if sum(n != 0 for r, n in slots) + len(reserved - active) > RG_MAX_CLAIMS:
        return RANGE_BUSY
    for (r, side), qty in held.items():
        largest = max([0] + [(n if side == 0 else -n) for rr, n in slots if rr == r])
        if largest + qty > (1 << 31) - (side == 0):
            return ARITHMETIC_OVERFLOW
    return 0


def plan_net(slots, word, dn, held=None):
    """Return the reason and redeemed lot-ticks. The caller owns a tentative row."""
    held = held or {}
    sign = 1 if dn > 0 else -1
    q = abs(dn)
    redeemed = 0
    for i, (r, n) in enumerate(slots):
        if r == word and n * sign < 0:
            m = min(q, abs(n))
            n += sign * m
            slots[i] = (r, n) if n else EMPTY
            redeemed += m * width(word)
            q -= m
            if not q:
                return 0, redeemed
    f = next((i for i, (r, n) in enumerate(slots) if r == word and n * sign > 0), None)
    if f is None:
        if EMPTY not in slots:
            return RANGE_BUSY, 0
        f = slots.index(EMPTY)
    lots = slots[f][1] + sign * q
    if not -(1 << 31) <= lots < 1 << 31:
        return ARITHMETIC_OVERFLOW, 0
    slots[f] = (word, lots)
    reason = holds_fit(slots, held)
    if reason:
        return reason, 0
    # Only the lots brought by this fill participate. Keep the original order
    # of opposite slots and the creation order of the surviving fresh pieces.
    opposite = [i for i, (_, n) in enumerate(slots) if n * sign < 0]
    pieces = [(f, q)]
    for c in opposite:
        remaining = abs(slots[c][1])
        for j in range(len(pieces)):
            idx, usable = pieces[j]
            if not remaining or not usable:
                continue
            bounds = [range_of(slots[i][0]) for i in (idx, c)]
            a, z = max(x[0] for x in bounds), min(x[1] for x in bounds)
            if a >= z:
                continue
            m = min(usable, remaining)
            active = {r for r, n in slots if n}
            reserved = {r for (r, side), n in held.items() if n}
            free = slots.count(EMPTY) - len(reserved - active)
            need = 0
            for i, (lo, hi) in zip((idx, c), bounds):
                pad, n = slots[i]
                parts = int(lo < a) + int(hi > z)
                need += parts - int(parts > 0 and abs(n) == m and pad not in reserved)
            if need > free:
                return 0, redeemed
            trial = slots.copy()
            parts = []
            for i, (lo, hi) in zip((idx, c), bounds):
                r, n = slots[i]
                d = m if n > 0 else -m
                trial[i] = (r, n - d) if n != d else EMPTY
                outside = [(pad_of(l, h), d) for l, h in ((lo, a), (z, hi)) if l < h]
                if outside and n == d and not (held.get((r, 0)) or held.get((r, 1))):
                    trial[i] = outside.pop(0)
                    if i == idx:
                        parts.append((i, m))
                for piece in outside:
                    if EMPTY not in trial:
                        return 0, redeemed
                    dest = trial.index(EMPTY)
                    trial[dest] = piece
                    if i == idx:
                        parts.append((dest, m))
            if holds_fit(trial, held):
                return 0, redeemed
            slots[:] = trial
            pieces[j] = (idx, usable - m)
            pieces.extend(parts)
            remaining -= m
            redeemed += (z - a) * m
    return 0, redeemed


class RangeBook(Book):
    def __init__(self, k, vpt, lo, *a, pool=None, sigma=20, spread_bps=SOLANA_DEFAULT_SPREAD_BPS, **kw):
        super().__init__(k, vpt, lo, *a, **kw)
        n = len(self.rows)
        self.pool, self.sigma, self.spread_bps = pool, sigma, spread_bps
        self.claims = [[EMPTY] * RG_MAX_CLAIMS for _ in range(n)]
        self.prem = [0] * n             # reserved premium of resting orders (atoms)
        self.orange = {}                # resting position -> (lo, hi, reserved premium per lot), ranged orders only
        self.pool_slope = [0] * TICKS
        self.pool_pay_at_0 = self.pool_wg_net = self.pool_e_bound = 0
        self.fill_ranges = []           # per fill of the last event: (taker range, maker range), None for a self fill
        self.gaps = []

    # ---- prices ----
    def _tail(self, d, up):
        """k*sigma*G(-d/sigma) for distance d >= 0 ticks, rounded up (up) or down."""
        if not self.sigma:
            return 0
        i = d * G_PER_UNIT // self.sigma if up else -(-d * G_PER_UNIT // self.sigma)
        if i >= G_ENTRIES:
            return 0
        x = self.k * self.sigma * G_TABLE[i]
        return -(-x // G_ONE) if up else x // G_ONE

    def _put(self, lo, p, up):
        """Unbounded E[max(0, lo - S)], S ~ Normal(p, sigma)."""
        return self.k * max(0, lo - p) + self._tail(abs(lo - p), up)

    def _call(self, hi, p, up):
        return self.k * max(0, p - hi) + self._tail(abs(p - hi), up)

    def put(self, lo, p, up):
        """The put the range really holds: settlement clamps S to [0, T], so it pays max(0, lo - S) - max(0, -S),
        priced put(lo) - put(0) and held inside [0, lo*k] (a review found the unbounded tail near 0 paid a short
        [1, T] about 5 atoms for a put worth at most 1)."""
        if lo == 0:
            return 0
        v = self._put(lo, p, up) - self._put(0, p, not up)
        return min(max(v, 0), lo * self.k)

    def call(self, hi, p, up):
        if hi == T:
            return 0
        v = self._call(hi, p, up) - self._call(T, p, not up)
        return min(max(v, 0), (T - hi) * self.k)

    def adj(self, rng, p, up):
        return self.put(rng[0], p, up) - self.call(rng[1], p, not up)

    def tails(self, rng, p, dn):
        """What an account pays the pool for dn lots (signed) of tails on rng at p, spread included."""
        if rng == FULL or not dn:
            return 0
        up, down = self.adj(rng, p, True), self.adj(rng, p, False)
        # Spread on the gross tail value put + call, not on |put - call| (which is about 0 on a symmetric range).
        gross = self.put(rng[0], p, True) + self.call(rng[1], p, True)
        spread = -(-gross * self.spread_bps // 10000)
        return dn * (up if dn > 0 else down) + abs(dn) * spread


    def cash(self, rng, p, dn):
        if rng == FULL:
            return dn * p * self.k
        ticks = p - rng[0] if dn > 0 else rng[1] - p
        return abs(dn) * ticks * self.k + self.tails(rng, p, dn)

    def rest_reserve(self, rng, price, side):
        if rng == FULL:
            return 0
        return _reserve(self.k, self.sigma, self.spread_bps, rng, price, side)

    @property
    def E(self):
        value = peak = self.pool_pay_at_0
        for slope in self.pool_slope[:-1]:
            value += slope
            peak = max(value, peak)
        return peak

    def rebuild_exposure(self):
        self.pool_wg_net = sum(row[0] for row in self.rows)
        self.pool_e_bound = abs(self.pool_wg_net) * T
        self.pool_slope = [self.pool_wg_net] * T + [0]
        self.pool_pay_at_0 = 0
        for slots in self.claims:
            for r, n in slots:
                if not n:
                    continue
                lo, hi = range_of(r)
                self.pool_e_bound += abs(n) * (hi - lo)
                self.pool_pay_at_0 += max(0, -n) * (hi - lo)
                for tick in range(lo, hi):
                    self.pool_slope[tick] += n

    def free(self, acct, row=None, agg=None, prem=None, E=None):
        value = super().free(acct, row, agg) - (self.prem[acct] if prem is None else prem)
        if acct == self.pool and (self.pool_e_bound or E is not None):
            value -= self.k * (self.E if E is None else E)
        return value

    def apply(self, ev):
        self.fill_ranges = []
        return super().apply(ev)

    def run(self, ev, out):
        op = ev[0]
        if op == 'limit':
            acct, side, price, qty = map(int, ev[1:5])
            pad = int(ev[5]) if len(ev) > 5 else 0
            if not 0 <= acct < len(self.rows):
                return 5
            if side not in (0, 1):
                return 6
            if not 0 <= price < TICKS:
                return 7
            if not qty:
                return 8
            rng = range_of(pad)
            if rng is None or rng[0] >= rng[1] or (pad and acct == self.pool):
                return BAD_RANGE
            if self.phase:
                return MARKET_CLOSED
            if acct == self.credit_owner and self.credit_limit:
                return CREDIT_OWNER
            return self.limit(acct, side, price, qty, out, rng)
        if op == 'cancel':
            info = self.orange.get(ev[4])
            reason = super().run(ev, out)
            if not reason and info:
                acct, side, price = ev[1:4]
                self.prem[acct] -= out[4] * info[2]
                self.agg[acct][side * 2] += out[4]
                self.agg[acct][side * 2 + 1] += price * out[4]
                del self.orange[ev[4]]
            return reason
        if op in ('close', 'settle'):
            if self.phase == 2 or (op == 'close' and self.phase):
                return MARKET_CLOSED
            self.orange.clear()
            self.prem = [0] * len(self.rows)
            if op == 'settle':
                s = min(T * self.k, max(0, (ev[1] - self.lo) * self.k // self.vpt))
                owed = self.pool_wg_net * s
                for a, slots in enumerate(self.claims):
                    for r, n in slots:
                        if n:
                            lo, hi = range_of(r)
                            v = min(max(s, lo * self.k), hi * self.k)
                            credit = n * ((v - lo * self.k) if n > 0 else (v - hi * self.k))
                            self.rows[a][1] += credit
                            owed += credit
                    slots[:] = [EMPTY] * RG_MAX_CLAIMS
                if owed:
                    self.rows[self.pool][1] -= owed
                self.pool_pay_at_0 = self.pool_e_bound = self.pool_wg_net = 0
                self.pool_slope = [0] * TICKS
        return super().run(ev, out)

    def limit(self, acct, side, price, qty, out, rng=FULL, preview=None):
        fills, rem = self.plan(acct, side, price, qty)
        if preview is None and rng == FULL and not self.orange:
            reason = super().limit(acct, side, price, qty, out)
            self.fill_ranges = [(FULL, FULL) if maker != acct else None for _, maker, _, _ in self.fills]
            return reason
        rt = pad_of(*rng)
        rows, aggs, claims, prems, holds = {}, {}, {}, {}, {}
        def account(a):
            if a not in rows:
                rows[a] = self.rows[a].copy()
                aggs[a] = self.agg[a].copy()
                prems[a] = self.prem[a]
            return rows[a]

        def held(a):
            if a not in holds:
                h = holds[a] = {}
                for (s, _), orders in self.levels.items():
                    for pos, who, lots in orders:
                        if who == a and pos in self.orange:
                            key = (pad_of(*self.orange[pos][:2]), s)
                            h[key] = h.get(key, 0) + lots
            return holds[a]

        def reserve(a, r, side, p, lots, unit):
            account(a)
            if r:
                h = held(a)
                h[r, side] = h.get((r, side), 0) + lots
                prems[a] += lots * unit
            else:
                aggs[a][2 * side] += lots
                aggs[a][2 * side + 1] += lots * p

        account(acct)
        deltas = {}
        base, wg, bound = self.pool_pay_at_0, self.pool_wg_net, self.pool_e_bound
        consumed = 0
        used = []
        for order, p, take in fills:
            pos, maker, remaining = order
            consumed += take == remaining
            info = self.orange.get(pos)
            rm = pad_of(*info[:2]) if info else 0
            reserve(maker, rm, 1-side, p, -take, info[2] if info else 0)
            used.append((rng, range_of(rm)) if maker != acct or rt or rm else None)
            if maker == acct and not (rt or rm):
                continue
            lots = take if side == 0 else -take
            if (rt or rm) and self.pool is None:
                return POOL_SHORT
            for a, r, n in ((acct, rt, lots), (maker, rm, -lots)):
                row = account(a)
                lo, hi = range_of(r)
                paid = self.cash((lo, hi), p, n)
                if r:
                    if a not in claims:
                        claims[a] = self.claims[a].copy()
                    reason, redeemed = plan_net(claims[a], r, n, held(a))
                    if reason:
                        return reason
                    paid -= redeemed * self.k
                    bound += abs(n) * (hi-lo) - 2 * redeemed
                    base += max(0, -n) * (hi-lo) - redeemed
                else:
                    row[0] += n
                    wg += n
                row[1] -= paid
                if rt or rm:
                    account(self.pool)[1] += paid
                    deltas[lo] = deltas.get(lo, 0) + n
                    deltas[hi] = deltas.get(hi, 0) - n
        bound += (abs(wg) - abs(self.pool_wg_net)) * T
        rests = rem and self.orders - consumed < self.capacity
        unit = self.rest_reserve(rng, price, side) if rests else 0
        if rests:
            reserve(acct, rt, side, price, rem, unit)
            if rt:
                reason = holds_fit(claims.get(acct, self.claims[acct]), held(acct))
                if reason:
                    return reason
        if any(not -(1 << 63) <= v < 1 << 63 for a in rows for v in (*rows[a][:2], prems[a])):
            return ARITHMETIC_OVERFLOW
        slopes = self.pool_slope
        if deltas:
            slopes = slopes.copy()
            d = 0
            for tick in range(T):
                d += deltas.get(tick, 0)
                slopes[tick] += d
        def projected_free(a, exact=False):
            f = super(RangeBook, self).free(a, rows[a], aggs[a]) - prems[a]
            if a != self.pool:
                return f
            if not exact and f >= self.k * bound:
                return f - self.k * bound
            peak = liability = base
            for slope in slopes[:-1]:
                liability += slope
                peak = max(peak, liability)
            return f - self.k * peak

        after = projected_free(acct, exact=preview is not None)
        if preview is not None:
            preview.update(projected=after, dropped=bool(rem and not rests))
        if after < 0 and preview is None:
            return COLLATERAL_SHORT
        if self.pool != acct and self.pool in rows and projected_free(self.pool) < 0:
            return POOL_SHORT
        if preview is not None:
            return 0
        for a in rows:
            self.rows[a], self.agg[a], self.prem[a] = rows[a], aggs[a], prems[a]
        for a, slots in claims.items():
            self.claims[a] = slots
        self.pool_slope, self.pool_pay_at_0 = slopes, base
        self.pool_wg_net, self.pool_e_bound = wg, bound
        self.fill_ranges = used
        for order, p, take in fills:
            order[2] -= take
            self.fills.append((order[0], order[1], p, take))
            if not order[2]:
                self.orange.pop(order[0], None)
                level = self.levels[(1-side, p)]
                level.pop(0)
                if not level:
                    del self.levels[(1-side, p)]
                    self.prices[1-side].remove(p)
                self.orders -= 1
            out[2] += 1
            out[3] += take
            out[5] += p * take
        if rem and not rests:
            out[1] = CAPACITY
        if rests:
            if (side, price) not in self.levels:
                self.levels[side, price] = []
                insort(self.prices[side], price)
            self.levels[side, price].append([self.pos, acct, rem])
            self.orders += 1
            out[4] = rem
            if rt:
                self.orange[self.pos] = (*rng, unit)
        self.gaps.extend((self.pos, a) for a in rows if a != acct and self.free(a) < 0)
        return 0

    def range_words(self):
        return [v for slots in self.claims for claim in slots for v in claim] + [self.pool_pay_at_0, self.E]

    def order_range(self, position):
        return self.orange.get(position, FULL)[:2]

    def position(self, acct):
        return dict(lots=self.rows[acct][0], claims=[
            dict(lo=range_of(r)[0], hi=range_of(r)[1], side='long' if n > 0 else 'short', lots=abs(n))
            for r, n in self.claims[acct] if n])


@lru_cache(maxsize=8192)
def _reserve(k, sigma, spread, rng, limit, side):
    # Table index rounding and spread on the gross premium can reverse local
    # monotonicity. Take the exact integer extremum across executable prices.
    model = RangeBook(k, 1, 0, accounts=0, sigma=sigma, spread_bps=spread)
    prices = range(limit + 1) if side == 0 else range(limit, T+1)
    return max(0, max(model.cash(rng, p, 1 if side == 0 else -1) for p in prices))
