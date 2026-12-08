// Part of contested.cuh, included only from there (inside namespace tc::engine::ip; under #if TC_CONTESTED_ON).
// One level of one side (level_pass), the next level with supply, one evaluation of the step from the
// guessed stocks (evaluate), and the captured fills' emission (TC_COLLATERAL).

// One level of one side: makers at `p` on side ms, takers of side ms ^ 1 in arrival
// order. Returns false when no residual demand reaches p (the side is done).
static __device__ __noinline__ bool level_pass(Ctx& c, uint32_t ms, uint32_t p, bool emit, uint32_t* inner,
                                              FillSpan* spans) {
  View& v = c.v;
  const uint32_t ts = ms ^ 1, n = c.n, t = threadIdx.x;
  const uint32_t l = ms * TICKS + p, b = v.seg[l], e = v.seg[l + 1], nm = e - b;
  // demand coordinate
  P2 tot = bscan(c, n, P2{0, 0}, Add{},
      [&](uint32_t i) {
        uint32_t r = v.res[i];
        if (!r) return P2{0, 0};
        uint32_t sp = v.esp[i];
        return P2{((sp >> 16) == ts && crosses(ts, sp & 0xffff, p)) ? (long long)r : 0, 0};
      },
      [&](uint32_t i, P2 pre) { v.X[i] = (unsigned long long)pre.a; });
  const unsigned long long T = (unsigned long long)tot.a;
  if (c.gt == 0) v.X[n] = T;
  gsync(c);
  if (T == 0) {
    if (spans) for (uint32_t i = c.gt; i < n; i += c.G) spans[i] = {0, 0, 0, v.cnt[i], 0, 0};
    return false;
  }
  // makers: arrive, leave, stock
  for (uint32_t m = b + c.gt; m < e; m += c.G) {
    uint32_t r = v.ref[m];
    v.a[m] = (r & STEP) ? v.X[r & ~STEP] : 0;
    uint32_t le = v.leave[m];
    v.L[m] = le == NONE ? INF64 : v.X[le];
    v.sp[m] = v.s[m];
  }
  gsync(c);
  if (!tiled_maker_intervals(c, b, e)) for (;;) {
    bscan(c, nm, P2{0, LLONG_MIN}, MaxPlus{},
          [&](uint32_t i) { uint32_t m = b + i; long long sp = v.sp[m]; return P2{sp, (long long)v.a[m] + sp}; },
          [&](uint32_t i, P2 pre) {
            uint32_t m = b + i;
            long long sp = v.sp[m];
            P2 inc = MaxPlus{}(pre, P2{sp, (long long)v.a[m] + sp});
            long long en = inc.a > inc.b ? inc.a : inc.b;
            v.end[m] = (unsigned long long)en;
            v.st[m] = (unsigned long long)(en - sp);
          });
    bool changed = false;
    for (uint32_t m = b + c.gt; m < e; m += c.G) {
      unsigned long long L = v.L[m];
      if (L == INF64) continue;
      unsigned long long st = v.st[m];
      uint32_t s = v.s[m];
      uint32_t ns = L <= st ? 0 : (L - st >= s ? s : uint32_t(L - st));
      if (ns != v.sp[m]) { v.sp[m] = ns; changed = true; }
    }
    if (!gor(c, changed)) break;
    (*inner)++;
  }
  // cumulative consumed stock and positive makers before each maker
  bscan(c, nm, P2{0, 0}, Add{}, [&](uint32_t i) { uint32_t sp = v.sp[b + i]; return P2{sp, sp ? 1 : 0}; },
        [&](uint32_t i, P2 pre) {
          v.cum[b + i] = (unsigned long long)pre.a;
          v.K[b + i] = uint32_t(pre.b);
          if ((emit || spans) && v.sp[b + i]) v.plist[b + uint32_t(pre.b)] = b + i;
        });
  // takers: a contiguous chunk each, cursors move forward (u0 grows with j)
  {
    const uint32_t ch = (n + c.G - 1) / c.G, lo = min(n, c.gt * ch), hi = min(n, lo + ch);
    uint32_t cA = b, cB = b, cC = b;  // first end > u0; first st >= u1; first st >= u0
    bool init = false;
    for (uint32_t j = lo; j < hi; ++j) {
      unsigned long long u0 = v.X[j], u1 = v.X[j + 1];
      if (emit) v.lvlcnt[j] = 0;
      if (u1 == u0) {
        if (spans) spans[j] = {0, 0, 0, v.cnt[j], 0, 0};
        continue;
      }
      if (!init) {
        cA = upper(v.end, b, e, u0);
        cB = lower(v.st, b, e, u1);
        cC = lower(v.st, b, e, u0);
        init = true;
      }
      while (cA < e && v.end[cA] <= u0) ++cA;
      while (cB < e && v.st[cB] < u1) ++cB;
      while (cC < e && v.st[cC] < u0) ++cC;
      // C(u) = cum[m*] + min(u - st[m*], sp[m*]) for the last m* with st < u
      unsigned long long C1 = 0, C0 = 0;
      if (cB > b) { uint32_t q = cB - 1; unsigned long long d = u1 - v.st[q]; C1 = v.cum[q] + (d < v.sp[q] ? d : v.sp[q]); }
      if (cC > b) { uint32_t q = cC - 1; unsigned long long d = u0 - v.st[q]; C0 = v.cum[q] + (d < v.sp[q] ? d : v.sp[q]); }
      uint32_t cons = uint32_t(C1 - C0);
      uint32_t count = 0;
      if (cB > cA) count = (v.K[cB - 1] + (v.sp[cB - 1] ? 1 : 0)) - v.K[cA];
      if (spans) spans[j] = {u0, u1, count ? b + v.K[cA] : 0, v.cnt[j], count, 0};
      v.res[j] -= cons;
      v.cnt[j] += count;
      v.filled[j] += cons;
      v.notional[j] += (unsigned long long)cons * p;
      if (emit) { v.lvlcnt[j] = count; v.tlo[j] = cA < e ? v.K[cA] : 0; }
    }
  }
  // makers: consumed in the step, and the taker that takes a maker's last lot
  {
    const uint32_t ch = (nm + c.G - 1) / c.G, lo = b + min(nm, c.gt * ch), hi = b + min(nm, c.gt * ch + ch);
    for (uint32_t m = lo; m < hi; ++m) {
      unsigned long long st = v.st[m];
      uint32_t sp = v.sp[m], s = v.s[m];
      v.cons[m] = T <= st ? 0 : (T - st >= sp ? sp : uint32_t(T - st));
      if (s && sp == s && st + s <= T) {
        uint32_t j = upper(v.X, 0, n + 1, st + s - 1) - 1;
        v.freed[m] = j;
        atomicAdd(&v.frees[j], 1u);
      }
    }
  }
  gsync(c);
  if (emit) {
    P2 ft = bscan(c, n, P2{0, 0}, Add{}, [&](uint32_t i) { return P2{v.lvlcnt[i], 0}; },
                  [&](uint32_t i, P2 pre) { v.fpre[i] = uint32_t(pre.a); });
    const uint32_t F = uint32_t(ft.a);
    if (c.gt == 0) v.fpre[n] = F;
    gsync(c);
    const uint32_t ch = (F + c.G - 1) / c.G, lo = min(F, c.gt * ch), hi = min(F, lo + ch);
    uint32_t j = lo < hi ? upper32(v.fpre, 0, n + 1, lo) - 1 : 0;
    for (uint32_t f = lo; f < hi; ++f) {
      while (v.fpre[j + 1] <= f) ++j;
      uint32_t r = f - v.fpre[j];
      uint32_t m = v.plist[b + v.tlo[j] + r];
      unsigned long long u0 = v.X[j], u1 = v.X[j + 1];
      unsigned long long x0 = u0 > v.st[m] ? u0 : v.st[m];
      unsigned long long x1 = u1 < v.end[m] ? u1 : v.end[m];
      uint32_t q = uint32_t(x1 - x0);
#ifdef TC_ENGINE_BREAK_EDGE  // broken build (record, prediction E4): ip's IP_BREAK_EDGE
      if (x0 == v.st[m] && x0 > u0 && q > 1) q -= 1;
#endif
      uint32_t idx = v.cur[j] + r;
      uint64_t* fw = reinterpret_cast<uint64_t*>(&c.fills[idx]);
      fw[0] = v.pos[m];
      fw[1] = uint64_t(v.acct[m]) | uint64_t(p) << 32;
      fw[2] = q;
      v.fmaker[idx] = m;
      v.ftaker[idx] = j;
      v.ffree[idx] = v.freed[m] == j ? 1 : 0;
      Ev x = load_ev(&c.ev[c.base + j]);
#if TC_COLLATERAL
      // P4.11: with collateral no balance moves here: the speculation is checked first (co_verify),
      // then every effect is applied (co_apply).
      if (false) {
#else
      if (v.acct[m] != x.account) {
#endif
        long long lots = ts == BID ? (long long)q : -(long long)q;
        long long cash = lots * (long long)p;
        Balance* tk = &c.m->accounts[x.account];
        Balance* mk = &c.m->accounts[v.acct[m]];
        atomicAdd(reinterpret_cast<unsigned long long*>(&tk->net_lots), (unsigned long long)lots);
#if TC_COLLATERAL
        (void)cash; (void)mk;
#else
        atomicAdd(reinterpret_cast<unsigned long long*>(&tk->cash_ticks), (unsigned long long)(-cash));
        atomicAdd(reinterpret_cast<unsigned long long*>(&mk->net_lots), (unsigned long long)(-lots));
        atomicAdd(reinterpret_cast<unsigned long long*>(&mk->cash_ticks), (unsigned long long)cash);
#endif
      }
    }
    gsync(c);
    for (uint32_t i = c.gt; i < n; i += c.G) v.cur[i] += v.lvlcnt[i];
    gsync(c);
  }
  return true;
}

// The next level with supply after `p` on side ms (NIL: none). p == NIL: the best.
static __device__ __noinline__ uint32_t next_level(Ctx& c, uint32_t ms, uint32_t p) {
  const uint32_t t = threadIdx.x;
  if (t == 0) c.sh->u[0] = ms == ASK ? NONE : 0;
  __syncthreads();
  for (uint32_t q = t; q < TICKS; q += blockDim.x) {
    bool ok = __ldcg(&c.v.supplied[ms * TICKS + q]) != 0;
    if (p != NIL) ok = ok && (ms == ASK ? q > p : q < p);
    if (ok) { if (ms == ASK) atomicMin(&c.sh->u[0], q); else atomicMax(&c.sh->u[0], q + 1); }
  }
  __syncthreads();
  uint32_t r = c.sh->u[0];
  __syncthreads();
  if (ms == ASK) return r == NONE ? NIL : r;
  return r == 0 ? NIL : r - 1;
}

// One evaluation of the step from the guessed stocks. Returns true when the guess
// reproduced itself. emit: write fills and balances (after convergence).
static __device__ __noinline__ bool evaluate(Ctx& c, bool emit, uint32_t* visits, uint32_t* inner,
                                             uint32_t* recorded = nullptr) {
  View& v = c.v;
  const uint32_t t = threadIdx.x, n = c.n;
  // entries: stock, per-round resets
  for (uint32_t x = c.gt; x < c.ne; x += c.G) {
    uint32_t r = v.ref[x];
    if (r & STEP) {
      uint32_t s = v.stock[r & ~STEP];
      v.s[x] = s;
    }
    v.sp[x] = 0; v.cons[x] = 0; v.freed[x] = NONE; v.leave[x] = NONE; v.canc[x] = NONE;
  }
  for (uint32_t l = c.gt; l < LEVELS; l += c.G) v.supplied[l] = 0;
  for (uint32_t i = c.gt; i < n; i += c.G) {
    v.cnt[i] = 0; v.filled[i] = 0; v.frees[i] = 0; v.notional[i] = 0;
    uint32_t k = v.kind[i];
    v.res[i] = k == K_LIMIT ? load_ev(&c.ev[c.base + i]).qty : 0;
  }
  gsync(c);
  for (uint32_t x = c.gt; x < c.ne; x += c.G) if (v.s[x]) v.supplied[v.lvl[x]] = 1;
  // cancels: find the target; the first one by the owner after its arrival is its leave
  for (uint32_t i = c.gt; i < n; i += c.G) {
    if (v.kind[i] != K_CANCEL) continue;
    Ev x = load_ev(&c.ev[c.base + i]);
    uint32_t l = x.side * TICKS + x.price, b = v.seg[l], e = v.seg[l + 1];
#if TC_MAKER_SLOTS && !defined(TC_ENGINE_BREAK_SLOT_CANCEL)
    uint32_t q = x.target >> 63 ? e : lower_outside(v.pos, b, e, x.target);
#else
    // (TC_ENGINE_BREAK_SLOT_CANCEL, broken build K4: the search before P4.5, by position)
    uint32_t q = lower(v.pos, b, e, x.target);
#endif
    uint32_t m = NONE;
    if (q < e && v.pos[q] == x.target && v.s[q] && x.target < c.positions[c.base + i]) m = q;
    v.cm[i] = m;
    if (m != NONE && v.acct[m] == x.account) atomicMin(&v.leave[m], i);
  }
  gsync(c);
  uint32_t here = 0;  // this evaluation's level visits (the same in every thread: next_level is grid-wide)
  const uint32_t room = recorded && n ? size_t(CHUNKS) * LEVELS * sizeof(uint32_t) / (n * sizeof(FillSpan)) : 0;
  for (uint32_t ms = 0; ms < 2; ++ms) {
    if (emit) for (uint32_t i = c.gt; i < n; i += c.G) v.cur[i] = v.opb[i];  // opb holds the fill starts here
    gsync(c);
    for (uint32_t p = next_level(c, ms, NIL); p != NIL; p = next_level(c, ms, p)) {
      (*visits)++;
      if (!emit && ++here > c.vmax) { c.vx = 1; return false; }  // a guess past its visit budget is abandoned (walked)
      // Stable bucketing has finished. Reuse its histogram scratch to retain
      // fill spans while the exact level walk is already producing them.
      auto* spans = here && here <= room ? reinterpret_cast<FillSpan*>(v.wcnt) + (here - 1) * n : nullptr;
      if (!level_pass(c, ms, p, emit, inner, spans)) break;
    }
  }
  // cancels' results
  for (uint32_t i = c.gt; i < n; i += c.G) {
    if (v.kind[i] != K_CANCEL) continue;
    uint32_t m = v.cm[i], why = NOT_FOUND, rem = 0;
    if (m != NONE && !(v.freed[m] != NONE && v.freed[m] < i) && !(v.leave[m] < i)) {
      Ev x = load_ev(&c.ev[c.base + i]);
      if (v.acct[m] != x.account) why = NOT_OWNER;
      else { why = OK; rem = v.s[m] - v.sp[m]; v.frees[i] = 1; v.canc[m] = i; }
    }
    v.cres[i] = why;
    v.crem[i] = rem;
  }
  gsync(c);
  // the live count (REMAINDER_DROPPED) and the new stocks
  bool same = true;
  bscan(c, n, P2{0, LLONG_MAX}, MinPlus{},
        [&](uint32_t i0) {
          uint32_t i = i0;
          long long w = (v.kind[i] == K_LIMIT && v.res[i]) ? 1 : 0;
          return P2{w - (long long)v.frees[i], (long long)ORDERS};
        },
        [&](uint32_t i0, P2 pre) {
          uint32_t i = i0;
          long long live = (long long)c.live0 + pre.a;
          if (live > pre.b) live = pre.b;
          uint32_t want = v.kind[i] == K_LIMIT ? v.res[i] : 0;
          bool dropped = want && live - (long long)v.frees[i] == (long long)ORDERS;
          uint32_t ns = dropped ? 0 : want;
          v.crem[i] = v.kind[i] == K_CANCEL ? v.crem[i] : (dropped ? 1u : 0u);  // limits: dropped flag
          if (ns != v.stock[i]) {
            same = false;
            if (!emit) v.stock[i] = ns;
          }
        });
  const bool converged = !gor(c, !same);
  if (recorded) *recorded = here <= room ? here : NONE;
  return converged;
}

#if TC_COLLATERAL
static __device__ __noinline__ void emit_captured_fills(Ctx& c, uint32_t passes, uint32_t total) {
  auto& v = c.v;
  const auto* spans = reinterpret_cast<const FillSpan*>(v.wcnt);
  for (uint32_t f = c.gt; f < total; f += c.G) {
    const uint32_t taker = upper32(v.opb, 0, c.n + 1, f) - 1, local = f - v.opb[taker];
    uint32_t lo = 0, hi = passes;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      const auto& span = spans[mid * c.n + taker];
      if (span.previous + span.count <= local) lo = mid + 1;
      else hi = mid;
    }
    const auto& span = spans[lo * c.n + taker];
    const uint32_t maker = v.plist[span.maker + local - span.previous];
    const auto left = max(span.start, v.st[maker]), right = min(span.end, v.end[maker]);
    uint32_t quantity = uint32_t(right - left);
#ifdef TC_ENGINE_BREAK_EDGE
    if (left == v.st[maker] && left > span.start && quantity > 1) --quantity;
#endif
    c.fills[f] = {v.pos[maker], v.acct[maker], v.lvl[maker] % TICKS, quantity, 0};
    v.fmaker[f] = maker;
    v.ftaker[f] = taker;
    v.ffree[f] = v.freed[maker] == taker;
  }
}
#endif

