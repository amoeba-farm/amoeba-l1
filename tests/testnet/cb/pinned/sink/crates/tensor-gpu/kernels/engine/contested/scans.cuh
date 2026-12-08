// Part of contested.cuh, included only from there (inside namespace tc::engine::ip; under #if TC_CONTESTED_ON).
// A market's scratch views, the block-wide and market-wide scans, the step's context (Ctx), event loads,
// fill spans, maker transfers, and the tile bound of the MaxPlus scan.

// (The test program's NT = 1,024 threads a market is gone: every loop strides by the
// block's own size, so the lane runs in the runtime's 32 to 128-thread blocks too.)
constexpr uint32_t LEVELS = 2 * TICKS;
constexpr uint32_t NONE = 0xffffffffu;
constexpr uint32_t STEP = 0x80000000u;  // entry ref: an in-step order (low bits: event)
constexpr unsigned long long INF64 = 0xffffffffffffffffull;
constexpr uint32_t RMAX = 64;  // rounds before the serial walk takes the step
constexpr uint32_t WARPS = 32;  // at most 1,024 threads a block

struct P2 { long long a, b; };
constexpr uint32_t CHUNKS = 256;  // stable bucket: event chunks (one warp each)

// Views of one market's scratch (global memory, 16-byte aligned arrays). One X-macro lists
// them, so that carve (pointers) and view_bytes (a constant, for the runtime's WalkWork)
// are the same layout. Counts in terms of S (events), E = ORDERS + S (entries), OPS =
// E + S + 2, p2s (the power of two above OPS), FC (fill capacity).
#define TC_ENGINE_VIEW(XF) \
  XF(kind, uint32_t, S + 1) XF(esp, uint32_t, S + 1) XF(res, uint32_t, S + 1) XF(stock, uint32_t, S + 1) XF(cnt, uint32_t, S + 1) \
  XF(filled, uint32_t, S + 1) XF(frees, uint32_t, S + 1) XF(cur, uint32_t, S + 1) XF(lvlcnt, uint32_t, S + 1) \
  XF(tlo, uint32_t, S + 1) XF(cm, uint32_t, S + 1) XF(cres, uint32_t, S + 1) XF(crem, uint32_t, S + 1) \
  XF(opb, uint32_t, S + 1) XF(ent_of_ev, uint32_t, S + 1) XF(fpre, uint32_t, S + 1) \
  XF(X, unsigned long long, S + 1) XF(notional, unsigned long long, S + 1) \
  XF(ref, uint32_t, E) XF(acct, uint32_t, E) XF(s, uint32_t, E) XF(sp, uint32_t, E) XF(lvl, uint32_t, E) \
  XF(leave, uint32_t, E) XF(freed, uint32_t, E) XF(cons, uint32_t, E) XF(canc, uint32_t, E) \
  XF(K, uint32_t, E + 1) XF(plist, uint32_t, E + 1) XF(alive, uint32_t, E + 1) \
  XF(pos, unsigned long long, E) XF(a, unsigned long long, E) XF(L, unsigned long long, E) \
  XF(st, unsigned long long, E) XF(end, unsigned long long, E) XF(cum, unsigned long long, E + 1) \
  XF(seg, uint32_t, LEVELS + 1) XF(icnt, uint32_t, LEVELS) XF(supplied, uint32_t, LEVELS) \
  XF(pj0, uint32_t, ORDERS) XF(pj1, uint32_t, ORDERS) XF(rk0, uint32_t, ORDERS) XF(rk1, uint32_t, ORDERS) \
  XF(F, uint32_t, ORDERS) XF(tail_lvl, uint32_t, ORDERS) XF(last_op, uint32_t, ORDERS) XF(lmark, uint32_t, ORDERS) \
  XF(wcnt, uint32_t, size_t(CHUNKS) * LEVELS) \
  XF(fmaker, uint32_t, FC) XF(ftaker, uint32_t, FC) XF(ffree, uint32_t, FC) XF(frank, uint32_t, FC + 1) \
  XF(E, int, OPS + 1) XF(tree, int, 2 * size_t(p2s)) \
  XF(okind, uint32_t, OPS) XF(oent, uint32_t, OPS) XF(oval, uint32_t, OPS) XF(onext, uint32_t, OPS) \
  XF(cls, uint32_t, S + 1) XF(uidx, uint32_t, S + 1) XF(segs, uint32_t, 2 * size_t(S) + 2) \
  XF(lvltot, unsigned long long, LEVELS) XF(sup, unsigned long long, LEVELS) \
  XF(sync, uint32_t, 16) XF(gtot, P2, 1024)
struct View {
#define TC_ENGINE_VIEW_FIELD(field, type, count) type* field;
  TC_ENGINE_VIEW(TC_ENGINE_VIEW_FIELD)
#undef TC_ENGINE_VIEW_FIELD
  uint32_t P2size;
};

TC_FN constexpr size_t al16(size_t x) { return (x + 15) & ~size_t(15); }
TC_FN constexpr uint32_t p2_above(size_t ops) { uint32_t p2 = 1; while (p2 < ops + 1) p2 <<= 1; return p2; }

// The bytes of one market's view for S events and FC fills (host and device).
__host__ __device__ constexpr size_t view_bytes(uint32_t S, uint32_t FC) {
  size_t off = 0;
  const size_t E = size_t(ORDERS) + S, OPS = E + S + 2;
  const uint32_t p2s = p2_above(OPS);
#define TC_ENGINE_VIEW_SIZE(field, type, count) off = al16(off + sizeof(type) * size_t(count));
  TC_ENGINE_VIEW(TC_ENGINE_VIEW_SIZE)
#undef TC_ENGINE_VIEW_SIZE
  (void)p2s;
  return al16(off);
}
TC_FN size_t carve(View* v, uint8_t* base, uint32_t S, uint32_t FC) {
  size_t off = 0;
  const size_t E = size_t(ORDERS) + S, OPS = E + S + 2;
  const uint32_t p2s = p2_above(OPS);
#define TC_ENGINE_VIEW_CARVE(field, type, count) v->field = reinterpret_cast<type*>(base + off); off = al16(off + sizeof(type) * size_t(count));
  TC_ENGINE_VIEW(TC_ENGINE_VIEW_CARVE)
#undef TC_ENGINE_VIEW_CARVE
  v->P2size = p2s;
  return al16(off);
}

// ---- block-wide scans (1,024 threads, each a contiguous chunk) -------------------
struct Sh {
  P2 w[WARPS + 2];
  uint32_t u[4];
  unsigned long long v[2];
};

#if TC_COLLATERAL
// P4.11: one effect of an event of the segment on one account (every field a delta, applied in
// 64-bit two's complement as the serial lane's own additions are).
struct CoEff {
  uint32_t j, acct;              // the event (segment index) and the account
  long long d[6];                // net lots, collateral, bid lots, bid cost, ask lots, ask cost
};
#if TC_CO_PREFIX_SCAN
struct CoPrefix {
  unsigned long long d[6];
};
#endif
struct CoWork {
  uint32_t cnt[ACCOUNTS], off[ACCOUNTS + 1], cur[ACCOUNTS];
  uint32_t first, big, cap, pad;
  CoEff* eff;                    // cap entries
  long long* livepre;            // the live count before each event of the segment
#if TC_CO_PREFIX_SCAN
  uint64_t* order[2];            // merge buffers of (event, reference) keys
  CoPrefix* prefix;              // cap + 1 entries
#endif
  unsigned long long invalid, retried, checked, pad2;  // counts (diagnostics: never read by a rule)
};
#endif
struct Ctx {
  MarketState* m;
  const TxVector* ev;
  const uint8_t* reasons;
  View v;
  uint32_t n, ne, live0, F0;
  const uint64_t* positions;  // each event's stream position (positions[base + i]): the runtime's window has gaps
  size_t base;
  FillRecord* fills;
  Sh* sh;
  uint32_t gt, G, blk, nblk, ork;  // grid thread, grid threads, block, blocks of this market
  // level visits one guessing evaluation may make before the attempt is abandoned (the
  // segment is then walked): scheduling only, set by ih_step for its segments; ~0 for ip.
  uint32_t vmax;
  uint32_t vx;  // set when an evaluation stopped at vmax (its guess unchanged: another round would stop again)
#if TC_COLLATERAL
  struct CoWork* co;    // P4.11: the admission check's scratch (window.cuh Work)
  uint32_t co_refused;  // after a failed ip_core: the first limit co_admits refuses (NONE: another cause)
#endif
};

// The market's barrier: __syncthreads for a block-a-market launch; across the grid for a
// cooperative launch (all blocks resident): the runtime's own grid barrier
// (parallel/group.cuh GridGroup: cooperative groups), not the test program's spin barrier.
static __device__ __noinline__ void gsync(Ctx& c) {
  if (c.nblk == 1) { __syncthreads(); return; }
  cooperative_groups::this_grid().sync();
}
static __device__ __noinline__ bool gor(Ctx& c, bool x) {
  bool b = __syncthreads_or(x);
  if (c.nblk == 1) return b;
  uint32_t k = c.ork++;
  uint32_t* f = c.v.sync + 4;
  if (threadIdx.x == 0) {
    if (c.blk == 0) atomicExch(&f[(k + 1) % 3], 0u);
    if (b) atomicOr(&f[k % 3], 1u);
  }
  gsync(c);
  return *reinterpret_cast<volatile uint32_t*>(&f[k % 3]) != 0;
}

template <class Op>
__device__ __forceinline__ P2 warp_incl(P2 x, Op op) {
  const uint32_t lane = threadIdx.x & 31;
#pragma unroll
  for (uint32_t d = 1; d < 32; d <<= 1) {
    P2 o{__shfl_up_sync(0xffffffffu, x.a, d), __shfl_up_sync(0xffffffffu, x.b, d)};
    if (lane >= d) x = op(o, x);
  }
  return x;
}

TC_FN P2 shfl_p2(P2 x, uint32_t src) { return P2{__shfl_sync(0xffffffffu, x.a, src), __shfl_sync(0xffffffffu, x.b, src)}; }
TC_FN P2 ld_p2(const P2* p) { return P2{__ldcg(&p->a), __ldcg(&p->b)}; }

// Exclusive scan over [0, n), across the market's threads (a contiguous chunk each):
// put(i, prefix of elements before i). op(earlier, later). Returns the total. Every
// thread of the market must call it; it ends with the market's barrier.
template <class Op, class Get, class Put>
__device__ __forceinline__ P2 bscan(Ctx& c, uint32_t n, P2 id, Op op, Get get, Put put) {
  Sh& sh = *c.sh;
  const uint32_t t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const uint32_t ch = (n + c.G - 1) / c.G, lo = min(n, c.gt * ch), hi = min(n, lo + ch);
  P2 acc = id;
  for (uint32_t i = lo; i < hi; ++i) acc = op(acc, get(i));
  const uint32_t nw = blockDim.x >> 5;  // warps of this block (1 to WARPS)
  P2 inc = warp_incl(acc, op);
  if (lane == 31) sh.w[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    P2 w = lane < nw ? sh.w[lane] : id;
    w = warp_incl(w, op);
    sh.w[lane] = w;
  }
  __syncthreads();
  P2 bpre = id, total = sh.w[nw - 1];
  if (c.nblk > 1) {
    if (t == 0) { c.v.gtot[c.blk] = total; __threadfence(); }
    gsync(c);
    if (warp == 0) {
      const uint32_t per = (c.nblk + 31) / 32, g0 = min(c.nblk, lane * per), g1 = min(c.nblk, g0 + per);
      P2 x = id;
      for (uint32_t g = g0; g < g1; ++g) x = op(x, ld_p2(&c.v.gtot[g]));
      P2 xi = warp_incl(x, op);
      P2 xe = shfl_p2(xi, lane ? lane - 1 : 0);
      if (lane == 0) xe = id;
      const uint32_t L = c.blk / per;
      P2 gl = shfl_p2(xe, L);
      P2 all = shfl_p2(xi, 31);
      if (lane == 0) {
        for (uint32_t g = L * per; g < c.blk; ++g) gl = op(gl, ld_p2(&c.v.gtot[g]));
        sh.w[WARPS] = gl;
        sh.w[WARPS + 1] = all;
      }
    }
    __syncthreads();
    bpre = sh.w[WARPS];
    total = sh.w[WARPS + 1];
  }
  P2 ex = shfl_p2(inc, lane ? lane - 1 : 0);
  if (lane == 0) ex = id;
  P2 pre = op(bpre, warp ? op(sh.w[warp - 1], ex) : ex);
  for (uint32_t i = lo; i < hi; ++i) {
    P2 g = get(i);
    put(i, pre);
    pre = op(pre, g);
  }
  gsync(c);
  return total;
}

struct MinMax {
  __device__ P2 operator()(P2 x, P2 y) const { return P2{x.a < y.a ? x.a : y.a, x.b > y.b ? x.b : y.b}; }
};
struct Add {
  __device__ P2 operator()(P2 x, P2 y) const { return P2{x.a + y.a, x.b + y.b}; }
};
// x -> max(x + a, b): first x then y.
struct MaxPlus {
  __device__ P2 operator()(P2 x, P2 y) const {
    long long q = x.b == LLONG_MIN ? LLONG_MIN : x.b + y.a;
    return P2{x.a + y.a, q > y.b ? q : y.b};
  }
};
// x -> min(x + a, b): first x then y.
struct MinPlus {
  __device__ P2 operator()(P2 x, P2 y) const {
    long long q = x.b == LLONG_MAX ? LLONG_MAX : x.b + y.a;
    return P2{x.a + y.a, q < y.b ? q : y.b};
  }
};

// first index in [lo, hi) with a[i] > v
TC_FN uint32_t upper(const unsigned long long* a, uint32_t lo, uint32_t hi, unsigned long long v) {
  while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (a[mid] > v) hi = mid; else lo = mid + 1; }
  return lo;
}
// first index in [lo, hi) with a[i] >= v
TC_FN uint32_t lower(const unsigned long long* a, uint32_t lo, uint32_t hi, unsigned long long v) {
  while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (a[mid] >= v) hi = mid; else lo = mid + 1; }
  return lo;
}
#if TC_MAKER_SLOTS
// P4.5 (found by the fuzz campaign):
// with maker slots a level's entries are NOT sorted by position: a slot quote's id (bit 63) is
// its position, and outside orders resting behind it have small ones. Only the outside orders keep
// increasing positions (slots/commit.cuh). The first index in [lo, hi) whose key is >= v, the key of
// an entry being the position of the nearest outside order at or before it in [b, ...] (0 if none):
// non-decreasing, and equal to the position itself at an outside order, so an outside order of
// position v is found exactly. A slot quote is never found (v has bit 63 clear for every outside
// order; a cancel naming a slot quote is refused on every lane by M8 rule 1, before this).
TC_FN uint64_t outside_key(const unsigned long long* a, uint32_t b, uint32_t i) {
  for (;;) {
    if (!(a[i] >> 63)) return a[i];
    if (i == b) return 0;
    --i;
  }
}
TC_FN uint32_t lower_outside(const unsigned long long* a, uint32_t lo, uint32_t hi, unsigned long long v) {
  const uint32_t b = lo;
  while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (outside_key(a, b, mid) >= v) hi = mid; else lo = mid + 1; }
  return lo;
}
#endif
TC_FN uint32_t upper32(const uint32_t* a, uint32_t lo, uint32_t hi, uint32_t v) {
  while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (a[mid] > v) hi = mid; else lo = mid + 1; }
  return lo;
}

// last index q <= pos with tree leaf <= v, or -1 (a min tree over E[0..])
TC_FN int prev_le(const int* tr, uint32_t P2size, int pos, int v) {
  if (pos < 0) return -1;
  uint32_t node = P2size + uint32_t(pos);
  if (tr[node] <= v) return pos;
  while (node > 1) {
    if ((node & 1) && tr[node - 1] <= v) {
      node = node - 1;
      while (node < P2size) node = tr[2 * node + 1] <= v ? 2 * node + 1 : 2 * node;
      return int(node - P2size);
    }
    node >>= 1;
  }
  return -1;
}

struct Ev {
  uint32_t op, side, account, price, qty;
  uint64_t target;
};
TC_FN Ev load_ev(const TxVector* tx) {
  // not __ldg (written in this launch); 8-byte loads (the runtime's trade arrays are 8-byte aligned)
  const unsigned long long* t8 = reinterpret_cast<const unsigned long long*>(tx);
  unsigned long long w0 = __ldcg(&t8[0]), w1 = __ldcg(&t8[1]), w2 = __ldcg(&t8[2]), w4 = __ldcg(&t8[4]);
  Ev e;
  e.op = (uint32_t(w0) >> 8) & 0xff;
  e.side = (uint32_t(w0) >> 16) & 0xff;
  e.account = uint32_t(w1);
  e.price = uint32_t(w1 >> 32);
  e.qty = uint32_t(w2);
  e.target = w4;
  return e;
}
constexpr uint32_t K_REJ = 0, K_LIMIT = 1, K_CANCEL = 2;



TC_FN bool crosses(uint32_t taker_side, uint32_t limit, uint32_t p) {
  return taker_side == BID ? limit >= p : limit <= p;
}

struct FillSpan {
  unsigned long long start, end;
  uint32_t maker, previous, count, pad;
};

TC_FN unsigned long long maker_exit(const View& v, uint32_t maker, unsigned long long enter,
                                    uint32_t& effective) {
  const auto arrival = max(enter, v.a[maker]);
  const auto cancel = v.L[maker];
  if (cancel == INF64) effective = v.s[maker];
  else effective = cancel <= arrival ? 0 : uint32_t(min(cancel - arrival, static_cast<unsigned long long>(v.s[maker])));
  return arrival + effective;
}

struct MakerTransfer {
  __device__ P2 operator()(P2 first, P2 second) const {
    // b=0 translates, b=1 replaces with a constant, b=2 is unresolved.
    return second.b ? second : P2{first.a + second.a, first.b};
  }
};

// Without cancellations the MaxPlus scan gives an upper bound at every tile
// boundary. Each exact exit map has integer slopes zero or one. Equal exits
// certify a constant. Preserving all the input width certifies a translation.
static __device__ __noinline__ bool tiled_maker_intervals(Ctx& c, uint32_t begin, uint32_t end) {
  constexpr uint32_t TILE = 16, REPLAY = 4;
  const uint32_t nm = end - begin;
  if (nm < 4 * TILE) return false;
  auto& v = c.v;
  bscan(c, nm, P2{0, LLONG_MIN}, MaxPlus{}, [&](uint32_t i) {
    const uint32_t m = begin + i;
    return P2{v.s[m], static_cast<long long>(v.a[m]) + v.s[m]};
  }, [&](uint32_t i, P2 before) {
    const uint32_t m = begin + i;
    v.st[m] = max(max(before.a, before.b), static_cast<long long>(v.a[m]));
    v.end[m] = v.st[m] + v.s[m];
  });
  bool clipped = false;
  for (uint32_t m = begin + c.gt; m < end; m += c.G)
    clipped |= v.s[m] && v.L[m] < v.end[m];
  if (!gor(c, clipped)) return true;

  const uint32_t tiles = (nm + TILE - 1) / TILE;
  for (uint32_t tile = c.gt; tile < tiles; tile += c.G) {
    const uint32_t lo = begin + tile * TILE, hi = min(end, lo + TILE);
    const unsigned long long bound = tile ? v.end[lo - 1] : 0;
    unsigned long long lower = 0, upper = bound;
    for (uint32_t m = lo; m < hi; ++m) {
      uint32_t effective;
      lower = maker_exit(v, m, lower, effective);
      upper = maker_exit(v, m, upper, effective);
    }
    v.st[lo] = lower;
    v.K[lo] = lower == upper ? 1 : upper - lower == bound ? 0 : 2;
  }
  gsync(c);

  bscan(c, tiles, P2{0, 0}, MakerTransfer{}, [&](uint32_t tile) {
    const uint32_t lo = begin + tile * TILE;
    return P2{static_cast<long long>(v.st[lo]), v.K[lo]};
  }, [&](uint32_t tile, P2 before) {
    const uint32_t lo = begin + tile * TILE;
    v.cum[lo] = before.a;
    v.alive[lo] = before.b != 2;
  });

  bool long_chain = false;
  for (uint32_t tile = c.gt; tile < tiles; tile += c.G) {
    uint32_t start = tile;
    while (start && tile - start < REPLAY && !v.alive[begin + start * TILE]) --start;
    if (!v.alive[begin + start * TILE]) long_chain = true;
    v.K[begin + tile * TILE] = start;
  }
  if (gor(c, long_chain)) return false;

  for (uint32_t tile = c.gt; tile < tiles; tile += c.G) {
    const uint32_t lo = begin + tile * TILE, hi = min(end, lo + TILE);
    const uint32_t start = v.K[lo], first = begin + start * TILE;
    unsigned long long at = v.cum[first];
    for (uint32_t m = first; m < lo; ++m) {
      uint32_t effective;
      at = maker_exit(v, m, at, effective);
    }
    for (uint32_t m = lo; m < hi; ++m) {
      uint32_t effective;
      at = maker_exit(v, m, at, effective);
      v.st[m] = at - effective;
      v.end[m] = at;
      v.sp[m] = effective;
    }
  }
  gsync(c);
  return true;
}

