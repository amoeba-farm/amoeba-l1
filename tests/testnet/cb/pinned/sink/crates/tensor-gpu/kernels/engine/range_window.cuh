// Included inside tc::engine. The book walker may recycle any physical order
// slot. Immutable origins recover the maker's range from its stream position.
TC_FN uint32_t rg_exchange(uint32_t& dst, uint32_t value) {
  return atomicExch(&dst, value);
}
TC_FN uint32_t rg_push_index(uint32_t& count) {
  return atomicAdd(&count, 1u);
}
TC_FN void rg_sum(int64_t& dst, int64_t delta) {
  if (!delta) return;
  atomicAdd(reinterpret_cast<unsigned long long*>(&dst), (unsigned long long)delta);
}
struct RangeOrigin {
  uint64_t position;
  uint32_t account, qty, range, side, price, next;
};
struct RangeFillPrice { uint32_t maker_range; int64_t maker_cash, taker_cash, reserve; };
struct RangeAccountPost { int64_t pool_cash, wg, base, exposure, ranged; };
static constexpr uint32_t RG_MAX_UNCERT = 256;
struct RangeUncertAccount {
  RangeClaim claims[RG_MAX_CLAIMS];
  RgHolds held;
  CoAgg agg;
  int64_t net_lots, collateral, prem;
};
template<uint32_t Tile> struct RangeWindow {
  const TxVector* events;
  const MarketState* market;
  RangeOrigin opening[ORDERS];
  uint32_t active[ACCOUNTS], used[ACCOUNTS], nactive;
  uint32_t order_head[ACCOUNTS], event_head[ACCOUNTS];
  uint32_t next[Tile + ORDERS + Tile], fill_event[ORDERS + Tile];
  uint32_t table[2*ORDERS];
  int64_t reserve[ORDERS+Tile];
  union {
    RgTailTable tails;
    RangeFillPrice prices[ORDERS+Tile];
    struct { SlotLink heads[2*TICKS], tails[2*TICKS]; } levels;
    RgHoldNode hold_nodes[ORDERS];  // exact path only
  };
  uint8_t is_ranged[ACCOUNTS];
  uint16_t uncert_id[ACCOUNTS];
  uint32_t slot_range[ORDERS];
  int64_t slot_reserve[ORDERS];
  RangeUncertAccount uncert[RG_MAX_UNCERT];
  uint32_t n_uncert, max_qty, needs_endpoints;
  union { uint32_t spare_count, walked_fills; };
  int64_t edges[TICKS], prefix[TICKS];
  RangeAccountPost total;
  uint32_t failed, needed;
  unsigned long long lots, ranged_lots;
};
template<uint32_t Tile> TC_FN void rg_activate(RangeWindow<Tile>& w, uint32_t a) {
  if (!rg_exchange(w.used[a], 1)) w.active[rg_push_index(w.nactive)] = a;
}
template<uint32_t Tile> TC_FN void rg_link_event(RangeWindow<Tile>& w, uint32_t a, uint32_t ref) {
  rg_activate(w, a);
  w.next[ref] = rg_exchange(w.event_head[a], ref + 1);
}
template<uint32_t Tile> TC_FN uint64_t rg_event_key(const RangeWindow<Tile>& w, uint32_t ref) {
  return ref < Tile ? uint64_t(ref) << 32 : (uint64_t(w.fill_event[ref-Tile]) << 32) | (ref-Tile);
}
// Sort one account's effects by (stream row, fill ordinal). Arrival order of
// grid atomics is immaterial. Bottom-up merge sort uses O(log n) local words.
template<uint32_t Tile> TC_FN uint32_t rg_merge(RangeWindow<Tile>& w, uint32_t a, uint32_t b) {
  uint32_t result = 0;
  uint32_t* tail = &result;
  while (a && b) {
    uint32_t& first = rg_event_key(w, a-1) < rg_event_key(w, b-1) ? a : b;
    *tail = first; tail = &w.next[first-1]; first = *tail;
  }
  *tail = a ? a : b;
  return result;
}
template<uint32_t Tile> TC_FN uint32_t rg_sorted_events(RangeWindow<Tile>& w, uint32_t a) {
  uint32_t bins[32]{};
  for (uint32_t node=w.event_head[a]; node;) {
    const uint32_t next=w.next[node-1]; w.next[node-1]=0;
    unsigned b=0;
    while (bins[b]) { node=rg_merge(w,node,bins[b]); bins[b++]=0; }
    bins[b]=node; node=next;
  }
  uint32_t head=0;
  for (uint32_t b : bins) if (b) head=rg_merge(w,head,b);
  return head;
}
TC_FN uint32_t rg_hash_pos(uint64_t p) {
  return uint32_t((p ^ (p >> 32)) * 2654435761u) & (2*ORDERS-1);
}
template<uint32_t Tile>
TC_FN uint32_t rg_origin_id(const RangeWindow<Tile>& w, const TxVector* ev,
    const uint64_t* pos, uint32_t count, uint64_t target, uint32_t side, uint32_t price) {
  if (count && target >= pos[0]) {
    uint32_t l = 0, h = count;
    while (l < h) {
      const uint32_t mid = l + (h - l) / 2;
      if (pos[mid] < target) l = mid + 1;
      else h = mid;
    }
    return l < count && pos[l] == target ? ORDERS+l : NIL;
  }
  (void)side; (void)price;
  for (uint32_t h=rg_hash_pos(target); w.table[h]; h=(h+1)&(2*ORDERS-1)) {
    const auto& o=w.opening[w.table[h]-1];
    if (o.position==target) return w.table[h]-1;
  }
  return NIL;
}
template<uint32_t Tile>
TC_FN uint32_t rg_origin_range(const RangeWindow<Tile>& w, const TxVector* ev,
    const uint64_t* pos, uint32_t count, uint64_t target, uint32_t side, uint32_t price) {
  const uint32_t id=rg_origin_id(w,ev,pos,count,target,side,price);
  return id==NIL ? 0 : id<ORDERS ? w.opening[id].range : ev[id-ORDERS].pad;
}
template<uint32_t Tile>
TC_FN unsigned long long rg_snapshot_level(const MarketState& m, RangeWindow<Tile>& w, uint32_t row) {
  unsigned long long lots=0;
  const uint32_t side = row / TICKS, price = row % TICKS;
  for (uint32_t s=m.levels[side][price].head; s!=NIL; s=m.orders[s].next) {
    const auto o=m.orders[s];
    rg_activate(w,o.account);
    if (m.order_range[s]) lots+=o.remaining;
    w.opening[s]={o.position,o.account,o.remaining,m.order_range[s],side,price,
                  rg_exchange(w.order_head[o.account],s+1)};
    for (uint32_t h=rg_hash_pos(o.position);;h=(h+1)&(2*ORDERS-1)) {
      if (!atomicCAS(w.table+h,0u,s+1)) break;
    }
  }
  return lots;
}
struct RangeSlotBound {
  uint32_t words[8]{}, n=0;
  bool overlap=false;
  TC_FN bool include(uint32_t r) {
    if (!r) return true;
    for (uint32_t i=0;i<n;++i) {
      if (words[i]==r) return true;
      if (rg_lo(r)<rg_hi(words[i]) && rg_lo(words[i])<rg_hi(r)) overlap=true;
    }
    if (n==8) return false;
    words[n++]=r;
    return true;
  }
};
template<uint32_t Tile>
TC_FN bool rg_pool_certified(const MarketState& m, const RangeWindow<Tile>& w) {
  const uint32_t pool=m.rterms.pool;
  if (!rg_has_pool(m.rterms) || w.order_head[pool] || w.event_head[pool]) return false;
  const __int128 R=w.ranged_lots, k=market_k(m);
  if (m.pool_e_bound + 2*R*CO_TOP > INT64_MAX) return false;
  // Charge each ranged leg once (opening or submitted). Its unspread cash
  // magnitude and redemptions are each <= one grid width. A mixed fill
  // has at most one opposite grid leg, and adds <= two widths of gross
  // liability. Spread is income, bounded by ceil(bps/10000) widths since
  // put_up + call_up <= (lo + T-hi)*k. This also bounds upward cash overflow.
  const __int128 bound=R*CO_TOP*k*(6+(uint64_t(m.rterms.spread_bps)+9999)/10000);
  const auto& b=m.accounts[pool];
  const __int128 free=co_free_at(k,b.net_lots,b.collateral,m.agg[pool])-m.prem[pool];
  const __int128 liability=free-bound < k*m.pool_e_bound ? rg_pool_max_e(&m) : m.pool_e_bound;
  return free-k*liability>=bound && rg_i64(b.collateral-bound) && rg_i64(b.collateral+bound);
}

template<uint32_t Tile>
TC_RG_OUTLINE void rg_classify(const MarketState& m, RangeWindow<Tile>& w, const TxVector* ev,
                               uint32_t a, uint32_t count, uint8_t* masks) {
  if (a==m.rterms.pool) { masks[a]=3; return; }
  RangeSlotBound slots{};
  bool fits=true;
  uint64_t lots=0, ranged=0, initial=0, cost[2]{};
  const int64_t k=market_k(m);
  const __int128 width=(__int128)CO_TOP*k;
  __int128 need=0, max_cash=0, incoming=0;
  for (uint32_t id=w.order_head[a]; id; id=w.opening[id-1].next) {
    const auto& o=w.opening[id-1];
    lots+=o.qty;
    if (o.range) { ranged+=o.qty; fits &= slots.include(o.range); }
    const __int128 unit=w.reserve[id-1];
    max_cash+=o.qty*(unit>width ? unit : width);
  }
  for (uint32_t id=w.event_head[a]; id; id=w.next[id-1]) {
    const auto& t=ev[id-1];
    if (t.op!=OP_LIMIT) continue;
    lots+=t.qty; incoming+=t.qty;
    const uint64_t ticks=t.side==BID ? t.price : CO_TOP-t.price;
    cost[t.side]+=t.qty*ticks;
    const __int128 unit=t.pad ? w.reserve[ORDERS+id-1] : (__int128)ticks*k;
    need+=t.qty*unit;
    max_cash+=t.qty*(unit>width ? unit : width);
    if (t.pad) { ranged+=t.qty; fits &= slots.include(t.pad); }
  }
  unsigned duplicates=0;
  for (unsigned i=0; i<RG_MAX_CLAIMS; ++i) {
    const auto c=m.claims[a][i];
    if (!c.range) continue;
    initial+=rg_abs(c.lots);
    fits &= slots.include(c.range);
    for (unsigned j=0;j<i;++j) if (m.claims[a][j].range==c.range) { ++duplicates; break; }
  }
  if (!slots.n) {
    const __int128 volume=(__int128)w.max_qty*count;
    masks[a]=co_margin_sides(m,a,cost[BID],cost[ASK],volume,volume*width);
    if (masks[a]!=3) atomicOr(&w.needs_endpoints,1u);
    return;
  }
  w.is_ranged[a]=1;
  const auto& b=m.accounts[a];
  const auto& g=m.agg[a];
  const __int128 free=co_free_at(k,b.net_lots,b.collateral,g)-m.prem[a];
  // A redemption credits at most one additional width for each ranged lot.
  max_cash+=ranged*width;
  fits &= !slots.overlap && slots.n+duplicates<=RG_MAX_CLAIMS && ranged+initial<=INT32_MAX;
  fits &= rg_i64(b.collateral-max_cash) && rg_i64(b.collateral+max_cash)
       && rg_i64((__int128)b.net_lots-lots) && rg_i64((__int128)b.net_lots+lots)
       && rg_i64(m.prem[a]+need) && rg_i64(g.bid_cost+incoming*CO_TOP) && rg_i64(g.ask_cost+incoming*CO_TOP)
       && rg_i64(g.bid_lots+incoming) && rg_i64(g.ask_lots+incoming);
  // Opening makers already reserved their placement rates. Filling or
  // cancelling releases that reserve. Only incoming limits can consume new
  // free collateral, by at most their exact reserve or grid-side debit.
  if (fits && free>=need) { masks[a]=3; return; }

  masks[a]=0;
  const uint32_t u=rg_push_index(w.n_uncert);
  if (u>=RG_MAX_UNCERT) { atomicOr(&w.failed,1u); return; }
  w.uncert_id[a]=uint16_t(u+1);
  auto& row=w.uncert[u];
  for (unsigned j=0;j<RG_MAX_CLAIMS;++j) row.claims[j]=m.claims[a][j];
  row.held={};
  for (uint32_t id=w.order_head[a]; id; id=w.opening[id-1].next) {
    const auto& o=w.opening[id-1];
    rg_hold_delta(row.held,o.range,o.side,o.qty);
  }
  row.agg=g; row.net_lots=b.net_lots; row.collateral=b.collateral; row.prem=m.prem[a];
}

// Admission projects only the taker. Release the maker reserve first on a
// self-fill, then apply the two legs in FIFO order to the same claim row.
TC_FN uint8_t rg_uncert_leg(const MarketState& m, RangeUncertAccount& row, uint32_t r,
                            uint32_t price, int64_t n, __int128& cash, __int128& net) {
  cash-=rg_cash(r,price,n,m.rterms,market_k(m));
  if (!r) { net+=n; return OK; }
  int64_t redeemed=0;
  const uint8_t why=rg_plan_net(row.claims,r,n,row.held,redeemed);
  cash+=(__int128)redeemed*market_k(m);
  return why;
}

TC_FN void rg_uncert_reserve(RangeUncertAccount& row, uint32_t r, uint32_t price, uint32_t side,
                             int64_t qty, int64_t rate, __int128& prem) {
  if (r) {
    rg_hold_delta(row.held,r,side,qty);
    prem+=(__int128)qty*rate;
  } else co_agg_add(row.agg,side,qty,price);
}

template<bool Compact, uint32_t Tile>
TC_RG_OUTLINE uint8_t rg_uncert_admit(const Walker& book, const RangeWindow<Tile>& w,
                                      uint32_t i, uint32_t best, const uint64_t* bm, std::integral_constant<bool,Compact>) {
  const auto& t=w.events[i];
  auto row=w.uncert[w.uncert_id[t.account]-1];  // discarded on rejection
  __int128 cash=row.collateral, net=row.net_lots, prem=row.prem;
  const uint32_t opp=t.side^1;
  uint32_t rem=t.qty, freed=0;
  while (rem && best!=NIL && (t.side==BID ? best<=t.price : best>=t.price)) {
    for (uint32_t slot=level_head<Compact>(*book.m,book.heads,opp,best);slot!=NIL && rem;slot=book.next<Compact>(slot)) {
      const auto& o=book.m->orders[slot];
      const uint32_t q=min(rem,o.remaining), rm=w.slot_range[slot];
      const int64_t n=t.side==BID ? int64_t(q) : -int64_t(q);
      const bool self=o.account==t.account;
      if (self) rg_uncert_reserve(row,rm,best,opp,-int64_t(q),w.slot_reserve[slot],prem);
      if (!self || rm || t.pad) {
        uint8_t why=rg_uncert_leg(*w.market,row,t.pad,best,n,cash,net);
        if (!why && self) why=rg_uncert_leg(*w.market,row,rm,best,-n,cash,net);
        if (why) return why;
      }
      rem-=q; freed+=q==o.remaining;
    }
    if (rem) best=opp==ASK ? (best+1<TICKS ? up_from(bm,best+1) : NIL) : (best ? down_from(bm,best-1) : NIL);
  }
  if (rem && book.live-freed<ORDERS) {
    if (t.pad) {
      if (!rg_hold_delta(row.held,t.pad,t.side,rem)) return RANGE_BUSY;
      const uint8_t why=rg_holds_fit(row.claims,row.held);
      if (why) return why;
      prem+=(__int128)rem*w.reserve[ORDERS+i];
    } else co_agg_add(row.agg,t.side,rem,t.price);
  }
  if (!rg_i64(cash) || !rg_i64(net) || !rg_i64(prem)) return ARITHMETIC_OVERFLOW;
  return co_free_at(market_k(*w.market),int64_t(net),int64_t(cash),row.agg)<prem ? COLLATERAL_SHORT : OK;
}

template<uint32_t Tile>
TC_RG_OUTLINE void rg_uncert_apply_fill(RangeWindow<Tile>& w, uint32_t i, uint32_t slot,
                                        uint32_t maker, uint32_t price, uint32_t q) {
  const auto& t=w.events[i];
  const uint32_t rm=w.slot_range[slot], maker_id=w.uncert_id[maker];
  if (maker_id) {
    auto& row=w.uncert[maker_id-1];
    __int128 prem=row.prem;
    rg_uncert_reserve(row,rm,price,t.side^1,-int64_t(q),w.slot_reserve[slot],prem);
    row.prem=int64_t(prem);
  }
  if (maker==t.account && !rm && !t.pad) return;
  for (unsigned leg=0;leg<2;++leg) {
    const uint32_t u=leg ? maker_id : w.uncert_id[t.account];
    if (!u) continue;
    auto& row=w.uncert[u-1];
    __int128 cash=row.collateral, net=row.net_lots;
    const int64_t n=(t.side^leg)==BID ? int64_t(q) : -int64_t(q);
    rg_uncert_leg(*w.market,row,leg ? rm : t.pad,price,n,cash,net);
    row.collateral=int64_t(cash); row.net_lots=int64_t(net);
  }
}

template<uint32_t Tile>
TC_RG_OUTLINE void rg_uncert_rest(RangeWindow<Tile>& w, uint32_t i, uint32_t slot, int64_t qty) {
  const auto& t=w.events[i];
  auto& row=w.uncert[w.uncert_id[t.account]-1];
  __int128 prem=row.prem;
  rg_uncert_reserve(row,w.slot_range[slot],t.price,t.side,qty,w.slot_reserve[slot],prem);
  row.prem=int64_t(prem);
}
template<uint32_t Tile>
TC_RG_OUTLINE void rg_uncert_cancel(RangeWindow<Tile>& w, uint32_t i, uint32_t slot, uint32_t qty) {
  rg_uncert_rest(w,i,slot,-int64_t(qty));
}

template<bool Compact, uint32_t Tile>
TC_RG_OUTLINE void walk_rg_hybrid(Walker& book, RangeWindow<Tile>& w, const uint8_t* reasons, uint32_t count) {
  for (uint32_t i=0;i<count;++i) {
    const auto& t=w.events[i];
    book.one<Compact>(i,book.positions[i],t.op,t.side,t.account,t.price,t.qty,t.target,0,reasons[i],
                      nullptr,0,nullptr,&w);
  }
}

// Block zero owns the FIFO. Compact links reuse the cancel hash once the
// immutable target references have been resolved. Fill records stay unpacked.
template<uint32_t Tile>
TC_RG_OUTLINE uint32_t serial_range_rg_hybrid(MarketState* book, RangeWindow<Tile>& w,
    MarketState* home, IndexScratch& index, uint64_t* bitmap, const uint8_t* reasons, const uint64_t* pos,
    uint32_t count, Outcome* out, FillRecord* fills, uint32_t* starts, SlotLink* rests,
    uint32_t* refs, bool resolved, const uint8_t* masks, EndpointBalance* endpoints) {
#if TC_PACKED_PENDING_REPLACE
  auto& heads=range_workspace.walk.market.heads;
  auto& tails=range_workspace.walk.market.tails;
#else
  auto& heads=w.levels.heads;
  auto& tails=w.levels.tails;
#endif
  for (uint32_t i=threadIdx.x;i<count;i+=blockDim.x) {
    rests[i]=0;
    if (resolved) continue;
    refs[i]=NIL;
    const auto& t=w.events[i];
    if (reasons[i]!=OK || t.op!=OP_CANCEL || t.target>=pos[i]) continue;
    const uint32_t id=rg_origin_id(w,w.events,pos,count,t.target,t.side,t.price);
    if (id!=NIL) refs[i]=id<ORDERS ? id : Walker::PENDING_SLOT|(id-ORDERS);
  }
  bool invalid=false;
  for (uint32_t s=threadIdx.x;s<ORDERS;s+=blockDim.x) {
    const auto& o=book->orders[s];
    invalid |= !slot_link_valid(o.next) || !slot_link_valid(o.prev);
    index.table[s]=pack_link(o.next);
    index.table[ORDERS+s]=pack_link(o.prev);
    const auto& origin=w.opening[s];
    index.where[s]=origin.qty ? uint16_t(origin.side<<10 | origin.price) : Walker::ABSENT_LEVEL;
  }
  for (uint32_t r=threadIdx.x;r<2*TICKS;r+=blockDim.x) {
    const auto& lv=book->levels[r/TICKS][r%TICKS];
    invalid |= !slot_link_valid(lv.head) || !slot_link_valid(lv.tail);
    heads[r]=pack_link(lv.head); tails[r]=pack_link(lv.tail);
  }
  const bool compact=!__syncthreads_or(invalid);
  if (!threadIdx.x) {
    Walker walk{book,home->accounts,home,&index,bitmap,bitmap+TICKS/64,false,fills,starts,out,pos,
                book->best_bid,book->best_ask,book->free_head,book->live,0};
    walk.rest_slots=rests; walk.cancel_refs=refs;
    walk.margin_certified=true; walk.margin_accounts=masks;
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
    walk.endpoints=endpoints;
#endif
    walk.links=index.table; walk.heads=heads; walk.tails=tails;
    if (compact) walk_rg_hybrid<true>(walk,w,reasons,count);
    else walk_rg_hybrid<false>(walk,w,reasons,count);
    book->best_bid=walk.best_bid; book->best_ask=walk.best_ask;
    book->free_head=walk.free_head; book->live=walk.live;
    book->executed=pos[count-1];
    w.walked_fills=walk.k;
  }
  __syncthreads();
  if (compact) {
    for (uint32_t s=threadIdx.x;s<ORDERS;s+=blockDim.x) {
      book->orders[s].next=unpack_link(index.table[s]);
      book->orders[s].prev=unpack_link(index.table[ORDERS+s]);
    }
    for (uint32_t r=threadIdx.x;r<2*TICKS;r+=blockDim.x)
      book->levels[r/TICKS][r%TICKS]={unpack_link(heads[r]),unpack_link(tails[r])};
  }
  __syncthreads();
  return w.walked_fills;
}

// Each maker releases a reserve at the immutable order's placement rate.
template<uint32_t Tile>
TC_FN void rg_price_order(const MarketState& m, RangeWindow<Tile>& w, const TxVector* ev,
    const uint8_t* reasons, uint32_t id) {
  if (id<ORDERS) {
    const auto& o=w.opening[id];
    w.reserve[id]=o.qty && o.range ? int64_t(rg_rest_prem<true>(o.range,o.price,o.side,m.rterms,market_k(m),&w.tails)) : 0;
  } else {
    const uint32_t i=id-ORDERS;
    const auto& t=ev[i];
    w.reserve[id]=reasons[i]==OK && t.op==OP_LIMIT && t.pad
        ? int64_t(rg_rest_prem<true>(t.pad,t.price,t.side,m.rterms,market_k(m),&w.tails)) : 0;
  }
}
template<uint32_t Tile>
TC_FN void rg_price_fill(const MarketState& m, RangeWindow<Tile>& w, const TxVector* ev,
    const uint64_t* pos, uint32_t n, const FillRecord& f, uint32_t j) {
  const auto& t=ev[w.fill_event[j]];
  const uint32_t origin=rg_origin_id(w,ev,pos,n,f.maker_position,t.side^1,f.price);
  const uint32_t rm=origin<ORDERS ? w.opening[origin].range : ev[origin-ORDERS].pad;
  auto& p=w.prices[j];
  p.maker_range=rm; p.reserve=w.reserve[origin];
  if (rm || t.pad) {
    const int64_t dn=t.side==BID ? int64_t(f.qty) : -int64_t(f.qty);
    p.taker_cash=int64_t(rg_cash(t.pad,f.price,dn,m.rterms,market_k(m)));
    p.maker_cash=int64_t(rg_cash(rm,f.price,-dn,m.rterms,market_k(m)));
  }
}

// The ordinary post has already moved the linear lots, notional and opening
// sums. Undo those contributions for ranged legs and apply the claim plan.
template<uint32_t Tile>
TC_FN void rg_post_account(MarketState& m, RangeWindow<Tile>& w, const TxVector* ev,
    const uint64_t* pos, const Outcome* out, const FillRecord* fills,
    const uint32_t* starts, uint32_t n, uint32_t a) {
  RangeAccountPost post{};
  RgHolds held{};
  RangeClaim before[RG_MAX_CLAIMS];
  bool changed_claims = false;
  for (uint32_t id=w.order_head[a]; id; id=w.opening[id-1].next) {
    const auto& o=w.opening[id-1];
    if (o.range) rg_hold_delta(held,o.range,o.side,o.qty);
  }
  const int64_t k = market_k(m);
  auto reserve = [&](uint32_t r, uint32_t side, uint32_t p, int64_t qty, int64_t rate) {
    if (!r || !qty) return;
    co_agg_add(m.agg[a], side, -qty, p);
    rg_hold_delta(held, r, side, qty);
    m.prem[a] += qty * rate;
  };
  auto leg = [&](uint32_t r, uint32_t p, int64_t dn, bool self, int64_t payment) {
    if (!r) {
      // The ordinary post has already applied a non-self whole-grid leg.
      if (self) {
        m.accounts[a].net_lots = int64_t((__int128)m.accounts[a].net_lots + dn);
        m.accounts[a].collateral = int64_t((__int128)m.accounts[a].collateral - payment);
      }
      post.wg += dn;
      post.pool_cash += payment;
      return;
    }
    if (!self) {
      // The linear post adds modulo 2^64. Its temporary row may wrap
      // before the ranged corrections restore the admitted balance.
      m.accounts[a].net_lots = int64_t((__int128)m.accounts[a].net_lots - dn);
      m.accounts[a].collateral = int64_t((__int128)m.accounts[a].collateral + (__int128)dn * p * k);
    }
    if (!changed_claims) {
      for (unsigned j = 0; j < RG_MAX_CLAIMS; ++j) before[j] = m.claims[a][j];
      changed_claims = true;
    }
    int64_t redeemed = 0;
    rg_plan_net(m.claims[a], r, dn, held, redeemed);
    const int64_t cash = payment - redeemed * k;
    m.accounts[a].collateral = int64_t((__int128)m.accounts[a].collateral - cash);
    post.pool_cash += cash;
  };
  for (uint32_t node=rg_sorted_events(w,a);node;node=w.next[node-1]) {
    const uint32_t ref=node-1;
    const uint32_t i=ref<Tile ? ref : w.fill_event[ref-Tile];
    if (out[i].status != STATUS_ACCEPTED && !out[i].fills && !out[i].rested) continue;
    const auto& t = ev[i];
    if (t.op == OP_CANCEL) {
      if (t.account == a && out[i].rested) {
        const uint32_t origin=rg_origin_id(w,ev,pos,n,t.target,t.side,t.price);
        const uint32_t r=origin<ORDERS ? w.opening[origin].range : ev[origin-ORDERS].pad;
        reserve(r,t.side,t.price,-int64_t(out[i].rested),w.reserve[origin]);
      }
      continue;
    }
    if (t.op != OP_LIMIT) continue;
    const uint32_t begin=ref<Tile ? starts[i] : ref-Tile;
    const uint32_t end=ref<Tile ? begin+out[i].fills : begin+1;
    for (uint32_t j=begin;j<end;++j) {
      const auto& f=fills[j];
      const bool maker = f.maker_account == a, taker = t.account == a;
      if (!maker && !taker) continue;
      const auto& price=w.prices[j];
      const uint32_t rm=price.maker_range;
      if (maker) reserve(rm, t.side ^ 1, f.price, -int64_t(f.qty),price.reserve);
      if (rm || t.pad) {
        const int64_t dn = t.side == BID ? int64_t(f.qty) : -int64_t(f.qty);
        if (taker) leg(t.pad, f.price, dn, maker, price.taker_cash);
        if (maker) leg(rm, f.price, -dn, taker, price.maker_cash);
      }
    }
    if (t.account == a) reserve(t.pad, t.side, t.price, out[i].rested, w.reserve[ORDERS+i]);
  }
  bool was = false, now = false;
  for (uint32_t i = 0; changed_claims && i < RG_MAX_CLAIMS; ++i) {
    const auto old = before[i], cur = m.claims[a][i];
    if (old.lots!=cur.lots || old.range!=cur.range) {
      rg_sum(w.edges[rg_lo(old.range)],-int64_t(old.lots));
      rg_sum(w.edges[rg_hi(old.range)],old.lots);
      rg_sum(w.edges[rg_lo(cur.range)],cur.lots);
      rg_sum(w.edges[rg_hi(cur.range)],-int64_t(cur.lots));
    }
    was |= old.lots != 0; now |= cur.lots != 0;
    post.base += (cur.lots < 0 ? -int64_t(cur.lots) * rg_width(cur.range) : 0)
               - (old.lots < 0 ? -int64_t(old.lots) * rg_width(old.range) : 0);
    post.exposure += rg_abs(cur.lots) * rg_width(cur.range)
                   - rg_abs(old.lots) * rg_width(old.range);
  }
  post.ranged = int(now) - int(was);
  rg_sum(w.edges[0],post.wg); rg_sum(w.edges[CO_TOP],-post.wg);
  rg_sum(w.total.wg,post.wg); rg_sum(w.total.pool_cash,post.pool_cash);
  rg_sum(w.total.base,post.base); rg_sum(w.total.exposure,post.exposure); rg_sum(w.total.ranged,post.ranged);
}
template<uint32_t Tile>
TC_FN void rg_post_pool(MarketState& m, const RangeWindow<Tile>& w) {
  const auto v=w.total;
  const int64_t wg=m.pool_wg_net+v.wg;
  m.pool_pay_at_0+=v.base;
  m.pool_e_bound+=v.exposure+(rg_abs(wg)-rg_abs(m.pool_wg_net))*CO_TOP;
  m.pool_wg_net=wg;
  m.ranged+=v.ranged;
  m.accounts[m.rterms.pool].collateral+=v.pool_cash;
}

// Preserve the engine contract: exact FIFO fill rows and outcome heads. The
// caller hashes the request and these fills after the window rejoins.
template<uint32_t Tile, class Group>
TC_RG_OUTLINE void rg_prepare_exact(RangeWindow<Tile>& w, Group group) {
  if (!group.rank()) w.spare_count=0;
  for (uint32_t i=group.rank();i<ORDERS;i+=group.size()) w.hold_nodes[i].range=0;
  group.sync();
  for (uint32_t j=group.rank();j<w.nactive;j+=group.size()) {
    const uint32_t a=w.active[j];
    uint32_t head=0;
    for (uint32_t id=w.order_head[a];id;id=w.opening[id-1].next) {
      const auto& o=w.opening[id-1];
      if (!o.range) continue;
      uint32_t ref=head;
      while (ref && w.hold_nodes[ref-1].range!=o.range) ref=w.hold_nodes[ref-1].next;
      if (!ref) {
        w.hold_nodes[id-1]={o.range,head,{0,0}};
        head=ref=id;
      }
      w.hold_nodes[ref-1].qty[o.side]+=o.qty;
    }
    w.order_head[a]=head;
  }
  group.sync();
  for (uint32_t i=group.rank();i<ORDERS;i+=group.size())
    if (!w.hold_nodes[i].range) w.fill_event[rg_push_index(w.spare_count)]=i;
  group.sync();
}

template<uint32_t Tile>
TC_RG_OUTLINE void rg_exact_window(MarketState* m, RangeWindow<Tile>& w, const TxVector* ev, const uint64_t* pos,
    const uint8_t* reasons, uint32_t count, Outcome* out, FillRecord* fills,
    uint32_t* starts, uint32_t* fill_count) {
  RgExactCache cache{w.order_head,w.fill_event,w.spare_count,w.hold_nodes,w.slot_reserve,0};
  uint32_t k = 0;
  for (uint32_t i = 0; i < count; ++i) {
    Outcome o{};
    o.position = m->executed = pos[i];
    uint8_t why = reasons[i];
    starts[i] = k;
    if (why == OK) {
      const auto* tx = ev + i;
      cache.rate=w.reserve[ORDERS+i];
      why = tx->op == OP_LIMIT ? do_limit<true>(m, tx, &o, nullptr, nullptr, fills + k, &cache)
          : tx->op == OP_CANCEL ? do_cancel<true>(m, tx, &o, nullptr, &cache) : do_cash(m, tx, &o, nullptr);
      if (tx->op==OP_LIMIT) k += o.fills;  // credit withdrawals encode a debit in the outcome head
    }
    o.status = why == OK ? STATUS_ACCEPTED : STATUS_REJECTED;
    if (why != OK) o.reason = why;
    out[i] = o;
  }
  *fill_count = k;
}

// Idle claims do not enter the ordinary FIFO formulas. Only a ranged order,
// a ranged opening maker, or a pool event with existing liability can affect
// admission or posting for an otherwise whole-grid window.
TC_FN bool rg_needs_accounting(const MarketState& m,const TxVector& row,uint8_t reason) {
  return reason==OK && ((row.op==OP_LIMIT && row.pad) ||
                        (row.account==m.rterms.pool && m.pool_e_bound));
}
template<uint32_t Tile,class Group>
TC_RG_OUTLINE bool rg_certify_window(const MarketState* m, RangeWindow<Tile>& rw, const TxVector* trades,
    const uint8_t* reasons, uint32_t count, uint8_t* masks, Group group) {
  if (!group.rank()) {
    rw.nactive=rw.failed=rw.n_uncert=rw.max_qty=rw.needs_endpoints=0;
    rw.total={}; rw.lots=rw.ranged_lots=0; rw.events=trades; rw.market=m;
  }
  for (uint32_t a=group.rank(); a<ACCOUNTS; a+=group.size()) {
    rw.used[a]=rw.order_head[a]=rw.event_head[a]=0;
    rw.is_ranged[a]=rw.uncert_id[a]=0;
    masks[a]=3;
  }
  for (uint32_t s=group.rank(); s<ORDERS; s+=group.size()) {
    rw.opening[s].qty=0;
    rw.slot_range[s]=m->order_range[s];
  }
  for (uint32_t s=group.rank(); s<2*ORDERS; s+=group.size()) rw.table[s]=0;
  for (uint32_t t=group.rank(); t<TICKS; t+=group.size()) {
    rw.edges[t]=0;
    rw.tails.value[0][t]=rg_tail(t,false,m->rterms.sigma,market_k(*m));
    rw.tails.value[1][t]=rg_tail(t,true,m->rterms.sigma,market_k(*m));
  }
  group.sync();
  // The pool can change on a mixed fill without owning an order or event.
  if (!group.rank() && rg_has_pool(m->rterms)) rg_activate(rw,m->rterms.pool);
  unsigned long long lots=0, ranged=0;
  uint32_t max_qty=0;
  for (uint32_t l=group.rank(); l<2*TICKS; l+=group.size()) ranged+=rg_snapshot_level(*m,rw,l);
  for (uint32_t i=group.rank(); i<count; i+=group.size()) if (reasons[i]==OK) {
    const auto& t=trades[i];
    rg_link_event(rw,t.account,i);
    if (t.op==OP_LIMIT) {
      lots+=t.qty;
      if (t.pad) ranged+=t.qty;
      max_qty=max(max_qty,t.qty);
    } else if (t.op!=OP_CANCEL) atomicOr(&rw.failed,1u);
  }
  if (lots) { atomicAdd(&rw.lots,lots); atomicMax(&rw.max_qty,max_qty); }
  if (ranged) atomicAdd(&rw.ranged_lots,ranged);
  group.sync();
  for (uint32_t id=group.rank(); id<ORDERS+count; id+=group.size()) {
    rg_price_order(*m,rw,trades,reasons,id);
    if (id<ORDERS) rw.slot_reserve[id]=rw.reserve[id];
  }
  if (!group.rank() && !rg_pool_certified(*m,rw)) atomicOr(&rw.failed,1u);
  group.sync();
  for (uint32_t j=group.rank(); j<rw.nactive; j+=group.size())
    rg_classify(*m,rw,trades,rw.active[j],count,masks);
  group.sync();
  return !rw.failed;
}
template<uint32_t Tile,class Group>
TC_RG_OUTLINE void post_certified_ranges(MarketState* m, RangeWindow<Tile>& rw, const TxVector* trades,
    const uint64_t* positions, uint32_t count, const Outcome* out,
    const FillRecord* fills, const uint32_t* fill_start, uint32_t fill_count, Group group) {
  for (uint32_t i=group.rank(); i<count; i+=group.size()) {
    for (uint32_t j=fill_start[i]; j<fill_start[i]+out[i].fills; ++j) {
      rw.fill_event[j]=i;
      if (fills[j].maker_account!=trades[i].account) {
        rg_link_event(rw,fills[j].maker_account,Tile+j);
      }
    }
  }
  group.sync();
  for (uint32_t j=group.rank(); j<fill_count; j+=group.size())
    rg_price_fill(*m,rw,trades,positions,count,fills[j],j);
  group.sync();
  for (uint32_t j=group.rank(); j<rw.nactive; j+=group.size())
    rg_post_account(*m,rw,trades,positions,out,fills,fill_start,count,rw.active[j]);
  group.sync();
  // Inclusive sum of the tick-edge changes reconstructs each slope.
  for (uint32_t d=1; d<TICKS; d*=2) {
    for (uint32_t t=group.rank(); t<TICKS; t+=group.size())
      rw.prefix[t]=rw.edges[t]+(t>=d ? rw.edges[t-d] : 0);
    group.sync();
    for (uint32_t t=group.rank(); t<TICKS; t+=group.size()) rw.edges[t]=rw.prefix[t];
    group.sync();
  }
  for (uint32_t t=group.rank(); t<TICKS; t+=group.size()) m->pool_slope[t]+=rw.edges[t];
  for (uint32_t s = group.rank(); s < ORDERS; s += group.size()) m->order_range[s] = 0;
  if (!group.rank()) {
    rg_post_pool(*m, rw);
    m->ranged_resting = 0;
  }
  group.sync();
  uint32_t rests = 0;
  for (uint32_t row = group.rank(); row < 2*TICKS; row += group.size()) {
    const uint32_t side = row/TICKS, price = row%TICKS;
    for (uint32_t s = m->levels[side][price].head; s != NIL; s = m->orders[s].next) {
      m->order_range[s] = rg_origin_range(rw, trades, positions, count, m->orders[s].position, side, price);
      rests += m->order_range[s] != 0;
    }
  }
  if (rests) atomicAdd(&m->ranged_resting, rests);
  group.sync();
}
