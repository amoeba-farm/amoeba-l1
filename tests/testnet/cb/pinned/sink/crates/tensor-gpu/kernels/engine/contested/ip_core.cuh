// Part of contested.cuh, included only from there (inside namespace tc::engine::ip; under #if TC_CONTESTED_ON).
// The step itself (ip_core: rounds until the guessed stocks reproduce themselves), the preflight scratch
// rebuild (!TC_COLLATERAL), and the classification into scan segments (classify).

static __device__ __noinline__ bool ip_core(Ctx& c, Outcome* out, uint32_t* fill_start, uint32_t k0, uint32_t rmax,
                                            uint64_t* st64, uint32_t& FTout, bool capacity_only = false) {
  MarketState* m = c.m;
  const TxVector* ev = c.ev;
  const uint8_t* reasons = c.reasons;
  const size_t base = c.base;
  const uint32_t n = c.n, t = threadIdx.x, gt = c.gt, G = c.G;
  FillRecord* fills = c.fills;
  Sh& sh = *c.sh;
  View& v = c.v;
  (void)fills;
  long long c0 = clock64();
  c.live0 = m->live;
  const uint32_t fh = m->free_head;
  // ---- the initial book: rank every chain (levels and the free list) by pointer jumping
  for (uint32_t s = gt; s < ORDERS; s += G) {
    uint32_t nx = m->orders[s].next;
    v.pj0[s] = nx == NIL ? s : nx;
    v.rk0[s] = nx == NIL ? 0 : 1;
    v.tail_lvl[s] = NONE;
    v.lmark[s] = 0;
  }
  gsync(c);
  for (uint32_t l = gt; l < LEVELS; l += G) {
    uint32_t tl = m->levels[l / TICKS][l % TICKS].tail;
    if (tl != NIL) v.tail_lvl[tl] = l;
  }
  {
    uint32_t *p0 = v.pj0, *p1 = v.pj1, *r0 = v.rk0, *r1 = v.rk1;
    for (uint32_t w = 1; w < ORDERS; w <<= 1) {
      for (uint32_t s = gt; s < ORDERS; s += G) { uint32_t q = p0[s]; r1[s] = r0[s] + (q == s ? 0 : r0[q]); p1[s] = p0[q]; }
      gsync(c);
      uint32_t* x = p0; p0 = p1; p1 = x; x = r0; r0 = r1; r1 = x;
    }
    v.pj0 = p0; v.rk0 = r0;  // end of each chain, distance to it
  }
  // per level: initial count; the free list from its top
  for (uint32_t l = gt; l < LEVELS; l += G) {
    uint32_t hd = m->levels[l / TICKS][l % TICKS].head;
    v.icnt[l] = hd == NIL ? 0 : v.rk0[hd] + 1;
  }
  const uint32_t fend = fh == NIL ? NONE : v.pj0[fh], frank = fh == NIL ? 0 : v.rk0[fh];
  c.F0 = fh == NIL ? 0 : frank + 1;
  // in-step limits by level, stable (a warp a chunk of events)
  const uint32_t CH = min(CHUNKS, G >> 5);  // event chunks: one a warp of the market, at most CHUNKS
  for (uint32_t x = gt; x < CH * LEVELS; x += G) v.wcnt[x] = 0;
  gsync(c);
  const uint32_t lane = t & 31, warp = gt >> 5, wch = (n + CH - 1) / CH;  // warps past CH idle
  const uint32_t wlo = warp < CH ? min(n, warp * wch) : n, whi = warp < CH ? min(n, wlo + wch) : n;
  for (uint32_t i = gt; i < n; i += G) {
    uint32_t k = K_REJ;
    if (reasons[base + i] == OK) k = ev[base + i].op == OP_LIMIT ? K_LIMIT : K_CANCEL;
    v.kind[i] = k;
    v.esp[i] = k == K_LIMIT ? (uint32_t(ev[base + i].side) << 16 | ev[base + i].price) : 0;
  }
  gsync(c);
  for (uint32_t i0 = wlo; i0 < whi; i0 += 32) {
    uint32_t i = i0 + lane;
    if (i < whi && v.kind[i] == K_LIMIT) {
      Ev x = load_ev(&ev[base + i]);
      atomicAdd(&v.wcnt[warp * LEVELS + x.side * TICKS + x.price], 1u);
    }
  }
  gsync(c);
  // segment offsets: [initial FIFO][in-step limits in arrival order] a level
  for (uint32_t l = gt; l < LEVELS; l += G) {
    uint32_t sum = 0;
    for (uint32_t w = 0; w < CH; ++w) sum += v.wcnt[w * LEVELS + l];
    v.seg[l] = v.icnt[l] + sum;  // size, scanned below
  }
  gsync(c);
  P2 tot = bscan(c, LEVELS, P2{0, 0}, Add{}, [&](uint32_t l) { return P2{v.seg[l], 0}; },
                 [&](uint32_t l, P2 pre) { v.seg[l] = uint32_t(pre.a); });
  if (gt == 0) v.seg[LEVELS] = uint32_t(tot.a);
  c.ne = uint32_t(tot.a);
  gsync(c);
  for (uint32_t l = gt; l < LEVELS; l += G) {
    uint32_t run = v.seg[l] + v.icnt[l];
    for (uint32_t w = 0; w < CH; ++w) { uint32_t q = v.wcnt[w * LEVELS + l]; v.wcnt[w * LEVELS + l] = run; run += q; }
  }
  // initial orders into their places; the free list as an array
  for (uint32_t s = gt; s < ORDERS; s += G) {
    uint32_t e = v.pj0[s];
    uint32_t l = v.tail_lvl[e];
    if (l != NONE) {
      uint32_t hd = m->levels[l / TICKS][l % TICKS].head;
      uint32_t x = v.seg[l] + (v.rk0[hd] - v.rk0[s]);
      const Order& o = m->orders[s];
      v.ref[x] = s; v.pos[x] = o.position; v.acct[x] = o.account; v.s[x] = o.remaining; v.lvl[x] = l;
    } else if (fh != NIL && e == fend) {
      v.F[frank - v.rk0[s]] = s;
    }
  }
  gsync(c);
  for (uint32_t i0 = wlo; i0 < whi; i0 += 32) {
    uint32_t i = i0 + lane;
    bool lim = i < whi && v.kind[i] == K_LIMIT;
    Ev x;
    uint32_t key = NONE;
    if (lim) { x = load_ev(&ev[base + i]); key = x.side * TICKS + x.price; }
    uint32_t grp = __match_any_sync(0xffffffffu, key);
    uint32_t rank = __popc(grp & ((1u << lane) - 1));
    uint32_t at = 0;
    if (lim) at = v.wcnt[warp * LEVELS + key] + rank;
    __syncwarp();
    if (lim) {
      if (rank == 0) v.wcnt[warp * LEVELS + key] += __popc(grp);
      v.ref[at] = STEP | i; v.pos[at] = c.positions[base + i]; v.acct[at] = x.account; v.lvl[at] = key; v.ent_of_ev[i] = at;
    }
    __syncwarp();
  }
  // the first guess: a limit that does not cross the step's opening book rests whole
  for (uint32_t i = gt; i < n; i += G) {
    uint32_t g = 0;
    if (v.kind[i] == K_LIMIT) {
      Ev x = load_ev(&ev[base + i]);
      uint32_t ob = x.side == BID ? m->best_ask : m->best_bid;
      bool cr = ob != NIL && (x.side == BID ? x.price >= ob : x.price <= ob);
      g = cr ? 0 : x.qty;
    }
    v.stock[i] = g;
  }
  gsync(c);
  long long c1 = clock64();
  // ---- rounds
  uint32_t rounds = 0, visits = 0, inner = 0;
  bool done = false;
  uint32_t visits1 = 0;
  uint32_t FT=0;
  long long c2;
#if TC_CO_CAPACITY_TILES
  if (capacity_only) {
#if TC_CO_BILATERAL_TICK
    const auto begin_plan=clock64();
    bool bilateral_ok=bilateral::mode && bilateral::trace(c,fill_start,k0,FT);
    if (!bilateral_ok && !capacity_trace(c,fill_start,k0,FT)) return false;
    if (!c.gt) atomicAdd(bilateral::counters+10,(unsigned long long)(clock64()-begin_plan));
#else
    if (!capacity_trace(c,fill_start,k0,FT)) return false;
#endif
    c2=clock64();
  } else
#endif
  {
#if TC_COLLATERAL
    uint32_t recorded = NONE;
#endif
    while (rounds < rmax) {
      rounds++;
#if TC_COLLATERAL
      const bool converged = evaluate(c, false, &visits, &inner, &recorded);
#else
      const bool converged = evaluate(c, false, &visits, &inner);
#endif
      if (converged) { done = true; break; }
      if (rounds == 1) visits1 = visits;
      // b20: an evaluation stopped at its visit budget left every guess as it was, so the
      // next round would repeat it exactly and stop again: give up now (b19 paid both rounds)
      if (c.vx) break;
    }
    if (!done) {
      if (gt == 0) { st64[13] += rounds; st64[19] += visits; }  // rounds and visits spent on a segment that did not converge
      gsync(c);
      return false;
    }
    c2 = clock64();
    // ---- emit: fill starts from the converged counts.
    P2 ftot = bscan(c, n, P2{0, 0}, Add{}, [&](uint32_t i) { return P2{v.cnt[i], 0}; },
                    [&](uint32_t i, P2 pre) { v.opb[i] = uint32_t(pre.a); fill_start[base + i] = k0 + uint32_t(pre.a); });
    FT = uint32_t(ftot.a);
    if (gt == 0) v.opb[n] = FT;
    gsync(c);
#if TC_COLLATERAL
    if (recorded != NONE) emit_captured_fills(c, recorded, FT);
    else
#endif
    {
      uint32_t dv = 0, di = 0;
      evaluate(c, true, &dv, &di);
    }
    gsync(c);
  }
#if TC_COLLATERAL
  {
    const uint32_t r = co_verify(c);
    if (r != NONE) {
      if (gt == 0) c.co->invalid++;
      c.co_refused = r;
      gsync(c);
      return false;  // nothing of the segment was written to the market
    }
    co_apply(c);
  }
#endif
  long long c3 = clock64();
  // ---- outcomes
  for (uint32_t i = gt; i < n; i += G) {
    uint64_t position = c.positions[base + i];
    uint32_t k = v.kind[i], status = STATUS_ACCEPTED, why = OK, nf = 0, filled = 0, rested = 0;
    uint64_t notional = 0;
    if (k == K_REJ) { status = STATUS_REJECTED; why = reasons[base + i]; }
    else if (k == K_LIMIT) {
      nf = v.cnt[i]; filled = v.filled[i]; notional = v.notional[i]; rested = v.stock[i];
      if (v.crem[i]) why = REMAINDER_DROPPED;
    } else {
      why = v.cres[i];
      if (why != OK) status = STATUS_REJECTED; else rested = v.crem[i];
    }
    unsigned long long* o8 = reinterpret_cast<unsigned long long*>(&out[base + i]);  // 8-byte stores
    o8[0] = position;
    o8[1] = uint64_t(status | why << 8) | uint64_t(nf) << 32;
    o8[2] = uint64_t(filled) | uint64_t(rested) << 32;
    o8[3] = notional;
    o8[4] = o8[5] = o8[6] = o8[7] = 0;
  }
  // ---- slots: the free list as a stack, ops in arrival order
  P2 otot = bscan(c, n, P2{0, 0}, Add{}, [&](uint32_t i) { return P2{(long long)v.frees[i] + (v.stock[i] ? 1 : 0), 0}; },
                  [&](uint32_t i, P2 pre) { v.opb[i] = uint32_t(pre.a); });
  const uint32_t OPS = uint32_t(otot.a);
  bscan(c, FT, P2{0, 0}, Add{}, [&](uint32_t f) { return P2{v.ffree[f], 0}; },
        [&](uint32_t f, P2 pre) { v.frank[f] = uint32_t(pre.a); });
  // fill_start of each event, market-local
  for (uint32_t f = gt; f < FT; f += G) {
    if (!v.ffree[f]) continue;
    uint32_t j = v.ftaker[f];
    uint32_t f0 = fill_start[base + j] - k0;
    uint32_t k = v.opb[j] + (v.frank[f] - v.frank[f0]);
    v.okind[k] = 1; v.oent[k] = v.fmaker[f];
  }
  for (uint32_t i = gt; i < n; i += G) {
    if (v.kind[i] == K_CANCEL && v.cres[i] == OK) { uint32_t k = v.opb[i]; v.okind[k] = 1; v.oent[k] = v.cm[i]; }
    if (v.stock[i]) { uint32_t k = v.opb[i] + v.frees[i]; v.okind[k] = 0; v.oent[k] = v.ent_of_ev[i]; }
  }
  gsync(c);
#if TC_CO_FIVE_STACK
  uint32_t new_head = NIL;
  const long long stack_begin=clock64();
  unsigned refused=0;
  const bool bound=five_stack::mode && five_stack::bind(c,OPS,new_head,refused);
  if (!bound) {
#endif
  const int F0 = int(c.F0);
  P2 dsum = bscan(c, OPS, P2{0, 0}, Add{}, [&](uint32_t k) { return P2{v.okind[k] ? 1 : -1, 0}; },
                  [&](uint32_t k, P2 pre) { v.E[k] = F0 + int(pre.a); });
  const uint32_t P2s = v.P2size;
  if (gt == 0) v.E[OPS] = F0 + int(dsum.a);
  gsync(c);
  for (uint32_t q = gt; q < P2s; q += G) v.tree[P2s + q] = q <= OPS ? v.E[q] : INT_MAX;
  gsync(c);
  for (uint32_t w = P2s >> 1; w >= 1; w >>= 1) {
    for (uint32_t q = w + gt; q < 2 * w; q += G) { int x = v.tree[2 * q], y = v.tree[2 * q + 1]; v.tree[q] = x < y ? x : y; }
    gsync(c);
  }
  // each op: the element on top before it (pop: its slot; push: its `next`)
  // oval: a slot | STEP: pending, low bits = the op whose slot it is
  for (uint32_t k = gt; k < OPS; k += G) {
    int d = v.E[k];
    uint32_t top = NIL;
    if (d > 0) {
      int q = prev_le(v.tree, P2s, int(k) - 1, d - 1);
      if (q >= 0) top = STEP | uint32_t(q);
      else top = (F0 - d >= 0 && F0 - d < int(ORDERS)) ? v.F[F0 - d] : NIL;
    }
    if (v.okind[k] == 0) {
      v.oval[k] = top;
    } else {
      v.onext[k] = top;
      uint32_t me = v.oent[k], r = v.ref[me];
      if (r & STEP) { uint32_t e2 = r & ~STEP; v.oval[k] = STEP | (v.opb[e2] + v.frees[e2]); }
      else v.oval[k] = r;
    }
  }
  gsync(c);
  for (;;) {
    bool pend = false;
    for (uint32_t k = gt; k < OPS; k += G) {
      uint32_t x = v.oval[k];
      if (x != NIL && (x & STEP)) { v.oval[k] = v.oval[x & ~STEP]; pend = true; }
    }
    if (!gor(c, pend)) break;
  }
  for (uint32_t k = gt; k < OPS; k += G) {
    if (v.okind[k] == 1) { uint32_t x = v.onext[k]; if (x != NIL && (x & STEP)) v.onext[k] = v.oval[x & ~STEP]; }
  }
#if TC_CO_FIVE_STACK
  // the free list's top at the end
  {
    int d = v.E[OPS];
    if (d > 0) {
      int q = prev_le(v.tree, P2s, int(OPS) - 1, d - 1);
      new_head = q >= 0 ? v.oval[q] : v.F[F0 - d];
    }
  }
  }
  gsync(c);
  const long long stack_bound=clock64();
#endif
  for (uint32_t s = gt; s < ORDERS; s += G) v.last_op[s] = NONE;
  gsync(c);
  for (uint32_t k = gt; k < OPS; k += G) {
    uint32_t s = v.oval[k];
    if (s < ORDERS) atomicMax(reinterpret_cast<int*>(&v.last_op[s]), int(k));
  }
#if !TC_CO_FIVE_STACK
  // the free list's top at the end
  uint32_t new_head = NIL;
  {
    int d = v.E[OPS];
    if (d > 0) {
      int q = prev_le(v.tree, P2s, int(OPS) - 1, d - 1);
      new_head = q >= 0 ? v.oval[q] : v.F[F0 - d];
    }
  }
#endif
  gsync(c);
  long long c4 = clock64();
#if TC_CO_FIVE_STACK
  if (!gt) {
    const unsigned i=atomicAdd(&five_stack::sample_count,1u);
    if (i<2048) {
      auto r=five_stack::samples[i];
      r[0]=c.F0;r[1]=n;r[2]=OPS;r[3]=bound;r[4]=refused;
      r[5]=stack_bound-stack_begin;r[6]=c4-c3;r[7]=stack_begin-c3;
    }
  }
#endif
  // ---- links: the live orders of each level at the end, in FIFO order
  const uint32_t NE = c.ne;
  auto slot_of = [&](uint32_t x) -> uint32_t {
    uint32_t r = v.ref[x];
    if (r & STEP) { uint32_t e2 = r & ~STEP; return v.oval[v.opb[e2] + v.frees[e2]]; }
    return r;
  };
  P2 ntot = bscan(c, NE, P2{0, 0}, Add{},
        [&](uint32_t x) { return P2{(v.s[x] && v.canc[x] == NONE && v.cons[x] < v.s[x]) ? 1 : 0, 0}; },
        [&](uint32_t x, P2 pre) {
          bool al = v.s[x] && v.canc[x] == NONE && v.cons[x] < v.s[x];
          v.alive[x] = al ? 1 + uint32_t(pre.a) : 0;
          if (al) v.plist[pre.a] = x;
        });
  const uint32_t NA = uint32_t(ntot.a);
  for (uint32_t l = gt; l < LEVELS; l += G) { m->levels[l / TICKS][l % TICKS].head = NIL; m->levels[l / TICKS][l % TICKS].tail = NIL; }
  gsync(c);
  // freed slots whose last life ended in this step
  for (uint32_t k = gt; k < OPS; k += G) {
    if (v.okind[k] != 1) continue;
    uint32_t s = v.oval[k];
    if (v.last_op[s] != k) continue;
    uint32_t me = v.oent[k];
    Order& o = m->orders[s];
    o.position = v.pos[me];
    o.account = v.acct[me];
    uint32_t prev = NIL;
    if (v.canc[me] != NONE) {
      // tc leaves a cancelled order's prev as its live predecessor at the cancel
      uint32_t tc = v.canc[me];
      o.remaining = v.s[me] - v.sp[me];
      uint32_t b = v.seg[v.lvl[me]];
      for (uint32_t y = me; y > b;) {
        --y;
        if (!v.s[y]) continue;
        if (v.freed[y] != NONE && v.freed[y] < tc) break;   // consumed before it: all ahead are gone
        if (v.canc[y] != NONE && v.canc[y] < tc) continue;   // cancelled before it
        prev = slot_of(y);
        break;
      }
    } else {
      o.remaining = 0;  // filled: it was the head (prev NIL)
    }
    o.prev = prev;
    o.next = v.onext[k];
  }
  gsync(c);
  for (uint32_t r = gt; r < NA; r += G) {
    uint32_t x = v.plist[r], l = v.lvl[x], s = slot_of(x);
    uint32_t pv = NIL, nx = NIL;
    if (r > 0) { uint32_t y = v.plist[r - 1]; if (v.lvl[y] == l) pv = slot_of(y); }
    if (r + 1 < NA) { uint32_t y = v.plist[r + 1]; if (v.lvl[y] == l) nx = slot_of(y); }
    Order& o = m->orders[s];
    o.position = v.pos[x];
    o.account = v.acct[x];
    o.remaining = v.s[x] - v.cons[x];
    o.prev = pv;
    o.next = nx;
    v.lmark[s] = 1 + l;
    if (pv == NIL) m->levels[l / TICKS][l % TICKS].head = s;
    if (nx == NIL) m->levels[l / TICKS][l % TICKS].tail = s;
  }
  gsync(c);
  // header: best prices, free head, live, executed (block 0 holds every price)
  if (c.blk == 0) {
    if (t == 0) { sh.u[1] = NONE; sh.u[2] = 0; }
    __syncthreads();
    for (uint32_t q = t; q < TICKS; q += blockDim.x) {
      if (m->levels[ASK][q].head != NIL) atomicMin(&sh.u[1], q);
      if (m->levels[BID][q].head != NIL) atomicMax(&sh.u[2], q + 1);
    }
    __syncthreads();
    if (t == 0) {
      m->best_ask = sh.u[1] == NONE ? NIL : sh.u[1];
      m->best_bid = sh.u[2] == 0 ? NIL : sh.u[2] - 1;
      m->free_head = new_head;
      m->live = ORDERS - uint32_t(v.E[OPS]);
      m->executed = c.positions[base + n - 1];
    }
  }
  gsync(c);
  if (gt == 0) {
    st64[0] += rounds; st64[1] += visits; st64[2] += inner; st64[4] += OPS; st64[5] += FT;
    st64[6] += c1 - c0; st64[7] += c2 - c1; st64[8] += c3 - c2; st64[9] += c4 - c3; st64[10] += clock64() - c4;
  }
#if TC_CO_CAPACITY_TILES
  if (capacity_only && !gt) atomicAdd(&tc_capacity_covered,1ull);
#endif
#if TC_CO_BILATERAL_TICK
  if(capacity_only)bilateral::remember(c,out);
#endif
  FTout = FT;
  return true;
}


#if !TC_COLLATERAL
// The preflight scratch the reference leaves after a step in which every preflight
// succeeded (bp's rebuild_scratch, made parallel). projected[a] = a's final balance for
// every account a fill projected; touched[j] = the j-th distinct account, in projection
// order, of the last event that projected more than j accounts. Each event's distinct
// count c_e is found by its own thread; with S_e = max c over the later events (a
// reversed scan), event e writes touched[j] for j in [S_e, c_e).
static __device__ __noinline__ void scratch_par(Ctx& c, MarketState* home, const Outcome* out, const uint32_t* fill_start,
                                                const FillRecord* fills) {
  View& v = c.v;
  const uint32_t n = c.n, gt = c.gt, G = c.G;
  const size_t base = c.base;
  uint32_t* flag = v.tail_lvl;  // ACCOUNTS words (ORDERS >= ACCOUNTS)
  uint32_t* ce = v.res;
  for (uint32_t a = gt; a < ACCOUNTS; a += G) flag[a] = 0;
  gsync(c);
  for (uint32_t e = gt; e < n; e += G) {
    uint32_t cnt = 0;
    if (c.reasons[base + e] == OK && c.ev[base + e].op == OP_LIMIT) {
      uint32_t taker = c.ev[base + e].account, nf = out[base + e].fills, f0 = fill_start[base + e];
      for (uint32_t j = 0; j < nf; ++j) {
        uint32_t a = fills[f0 + j].maker_account;
        if (a == taker) continue;
        flag[a] = 1;
        flag[taker] = 1;
        // distinct accounts so far, in projection order: taker, then each new maker
        if (cnt == 0) cnt = 1;
        bool seen = false;
        for (uint32_t q = 0; q < j && !seen; ++q) seen = fills[f0 + q].maker_account == a;
        if (!seen) cnt++;
      }
    }
    ce[e] = cnt;
  }
  gsync(c);
  for (uint32_t a = gt; a < ACCOUNTS; a += G)
    if (flag[a]) home->preflight.projected[a] = home->accounts[a];
  bscan(c, n, P2{LLONG_MAX, 0}, MinMax{},
        [&](uint32_t i0) { return P2{LLONG_MAX, (long long)ce[n - 1 - i0]}; },
        [&](uint32_t i0, P2 pre) {
          uint32_t e = n - 1 - i0, later = uint32_t(pre.b < 0 ? 0 : pre.b), cnt = ce[e];
          if (cnt <= later) return;
          uint32_t taker = c.ev[base + e].account, nf = out[base + e].fills, f0 = fill_start[base + e], len = 0;
          for (uint32_t j = 0; j < nf && len < cnt; ++j) {
            uint32_t a = fills[f0 + j].maker_account;
            if (a == taker) continue;
            if (len == 0) { if (later == 0) home->preflight.touched[0] = taker; len = 1; }
            bool seen = false;
            for (uint32_t q = 0; q < j && !seen; ++q) seen = fills[f0 + q].maker_account == a;
            if (seen) continue;
            if (len >= later) home->preflight.touched[len] = a;
            len++;
          }
        });
}
#endif
constexpr uint32_t SEG_RMAX = 2;
constexpr uint32_t C_UNSURE = 0, C_FRIEND = 1;

// Classification; returns the number of scan segments (v.segs: start, end pairs).
static __device__ __noinline__ uint32_t classify(Ctx& c, const IndexScratch* gs, uint32_t lmin) {
  View& v = c.v;
  MarketState* home = c.m;
  const uint32_t n = c.n, gt = c.gt, G = c.G;
  const uint32_t OA = home->best_ask, OB = home->best_bid;
  for (uint32_t l = gt; l < LEVELS; l += G) v.lvltot[l] = 0;
  for (uint32_t i = gt; i < n; i += G) {
    uint32_t k = K_REJ;
    if (c.reasons[c.base + i] == OK) k = c.ev[c.base + i].op == OP_LIMIT ? K_LIMIT : K_CANCEL;
    v.kind[i] = k;
    v.esp[i] = k == K_LIMIT ? (uint32_t(c.ev[c.base + i].side) << 16 | c.ev[c.base + i].price) : 0;
  }
  gsync(c);
  for (uint32_t h = gt; h < HSIZE; h += G) {
    uint32_t e = gs->table[h];
    if (!e) continue;
    uint32_t w = gs->where[e - 1];
    atomicAdd(&v.lvltot[(w >> 10) * TICKS + (w & 1023)], (unsigned long long)home->orders[e - 1].remaining);
  }
  gsync(c);
  // opening supply: asks at or below p (sup[ASK*TICKS + p]), bids at or above p (sup[p])
  P2 tb = bscan(c, TICKS, P2{0, 0}, Add{}, [&](uint32_t p) { return P2{(long long)v.lvltot[ASK * TICKS + p], (long long)v.lvltot[p]}; },
                [&](uint32_t p, P2 pre) {
                  v.sup[ASK * TICKS + p] = pre.a + v.lvltot[ASK * TICKS + p];
                  v.sup[p] = pre.b;  // bids below p, turned around below
                });
  for (uint32_t p = gt; p < TICKS; p += G) v.sup[p] = (unsigned long long)tb.b - v.sup[p];
  gsync(c);
  // kd: 1 buy taker, 2 sell taker (crossing the opening best), 3 ask that may join at or
  // inside the opening touch, 4 bid that may join likewise, 5 other non-crossing limit.
  for (uint32_t i = gt; i < n; i += G) {
    uint32_t kd = 0;
    if (v.kind[i] == K_LIMIT) {
      uint32_t sp = v.esp[i], side = sp >> 16, p = sp & 0xffff;
      if (side == BID) kd = OA != NIL && p >= OA ? 1 : (OB != NIL && p >= OB ? 4 : 5);
      else kd = OB != NIL && p <= OB ? 2 : (OA != NIL && p <= OA ? 3 : 5);
    }
    v.cls[i] = kd << 4;
  }
  gsync(c);
  // taker demand by side (inclusive) against the opening supply at or through its limit
  // plus the joins at the touch before it (exclusive): a covered taker fills whole
  bscan(c, n, P2{0, 0}, Add{},
        [&](uint32_t i) {
          uint32_t kd = v.cls[i] >> 4;
          long long q = (kd == 1 || kd == 2) ? (long long)c.ev[c.base + i].qty : 0;
          return P2{kd == 1 ? q : 0, kd == 2 ? q : 0};
        },
        [&](uint32_t i, P2 pre) { v.X[i] = (unsigned long long)pre.a; v.notional[i] = (unsigned long long)pre.b; });
  bscan(c, n, P2{0, 0}, Add{},
        [&](uint32_t i) {
          uint32_t kd = v.cls[i] >> 4;
          long long q = (kd == 3 || kd == 4) ? (long long)c.ev[c.base + i].qty : 0;
          return P2{kd == 3 ? q : 0, kd == 4 ? q : 0};
        },
        [&](uint32_t i, P2 pre) {
          uint32_t kd = v.cls[i] >> 4;
          if (kd == 1 || kd == 2) {
            uint32_t p = v.esp[i] & 0xffff;
            unsigned long long q = c.ev[c.base + i].qty;
            bool ok = kd == 1 ? v.X[i] + q <= v.sup[ASK * TICKS + p] + (unsigned long long)pre.a
                              : v.notional[i] + q <= v.sup[p] + (unsigned long long)pre.b;
            v.cls[i] = (ok ? C_FRIEND : C_UNSURE) | kd << 4;
          }
        });
  // a non-crossing limit rests whole when no limit before it on the other side that may
  // rest (any but a covered taker) is at or through its price
  bscan(c, n, P2{LLONG_MAX, -1}, MinMax{},
        [&](uint32_t i) {
          uint32_t cl = v.cls[i], kd = cl >> 4;
          if (v.kind[i] != K_LIMIT || ((kd == 1 || kd == 2) && (cl & 15) == C_FRIEND)) return P2{LLONG_MAX, -1};
          uint32_t sp = v.esp[i];
          return (sp >> 16) == ASK ? P2{(long long)(sp & 0xffff), -1} : P2{LLONG_MAX, (long long)(sp & 0xffff)};
        },
        [&](uint32_t i, P2 pre) {
          uint32_t cl = v.cls[i], kd = cl >> 4;
          if (v.kind[i] != K_LIMIT) { v.cls[i] = C_FRIEND; return; }
          if (kd == 1 || kd == 2) return;
          uint32_t sp = v.esp[i], p = sp & 0xffff;
          bool ok = (sp >> 16) == BID ? (long long)p < pre.a : (long long)p > pre.b;
          v.cls[i] = (ok ? C_FRIEND : C_UNSURE) | kd << 4;
        });
  // runs of friendly events between unsure ones; the long ones are segments
  P2 nu = bscan(c, n, P2{0, 0}, Add{}, [&](uint32_t i) { return P2{(v.cls[i] & 15) == C_UNSURE ? 1 : 0, 0}; },
                [&](uint32_t i, P2 pre) { if ((v.cls[i] & 15) == C_UNSURE) v.uidx[pre.a] = i; });
  const uint32_t NU = uint32_t(nu.a);
  // b19: 99% or more friendly: one segment for the whole step (b18's 90% let whole-step
  // attempts with up to 10% unsure events fail on the structured stream); otherwise the
  // friendly runs between unsure events are the segments
  if (uint64_t(NU) * 100 <= n) {
    if (gt == 0) { v.segs[0] = 0; v.segs[1] = n; }
    gsync(c);
    return 1;
  }
  P2 ns = bscan(c, NU + 1, P2{0, 0}, Add{},
                [&](uint32_t r) {
                  uint32_t s0 = r ? v.uidx[r - 1] + 1 : 0, s1 = r < NU ? v.uidx[r] : n;
                  return P2{s1 >= s0 + lmin && s1 > s0 ? 1 : 0, 0};
                },
                [&](uint32_t r, P2 pre) {
                  uint32_t s0 = r ? v.uidx[r - 1] + 1 : 0, s1 = r < NU ? v.uidx[r] : n;
                  if (s1 >= s0 + lmin && s1 > s0) { v.segs[2 * pre.a] = s0; v.segs[2 * pre.a + 1] = s1; }
                });
  return uint32_t(ns.a);
}
