#pragma once
// Included inside engine::ip. Use ip_core's ordered [initial FIFO, new limit]
// lists. On success populate exactly the same trace fields as evaluate(emit)
// for its existing collateral effects, exact physical free stack and links.
namespace cap = ::tc::engine::capacity;
struct CapacityWork {
  union {
    cap::Tree tree;
#if TC_CO_CAPACITY_PREVIEW
    struct {
      unsigned first_cancel[cap::WIDTH];
#if TC_CO_CAPACITY_PREVIEW_ROUNDS
      unsigned retained[2][cap::WIDTH];
#endif
    } preview;
#endif
  };
  cap::Action event[cap::WIDTH];
};
static_assert(sizeof(CapacityWork)<=sizeof(uint32_t)*CHUNKS*LEVELS,"reuse the finished level histogram");
struct CapacityGroup {
  Ctx& c;
  TC_FN unsigned rank() const { return c.gt; }
  TC_FN unsigned size() const { return c.G; }
  TC_FN void sync() const { gsync(c); }
};
__device__ unsigned long long tc_capacity_covered;
#if TC_CO_CAPACITY_PREVIEW
__device__ unsigned long long tc_capacity_all_retained;
#if TC_CO_CAPACITY_PREVIEW_ROUNDS
__device__ unsigned long long tc_capacity_resolved_drops;
#endif

struct CapacityRequirement {
  __device__ P2 operator()(P2 left, P2 right) const {
    return {left.a+right.a,max(left.b,right.b-left.a)};
  }
};

template<class Emit>
static __device__ bool capacity_preview(Ctx& c,CapacityWork& scratch,Emit emit) {
  auto& actions=scratch.event;
  auto& first_cancel=scratch.preview.first_cancel;
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    first_cancel[i]=NONE;
#if TC_CO_CAPACITY_PREVIEW_ROUNDS
    scratch.preview.retained[0][i]=actions[i].op==cap::ADD;
#endif
  }
  gsync(c);
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    const auto a=actions[i];
    if (a.op==cap::CANCEL && a.matches && a.owner && actions[a.value].op==cap::ADD)
      atomicMin(&first_cancel[a.value],i);
  }
  gsync(c);
  // The all-retained hypothesis fixes each ADD's lifetime. The maximum
  // required opening is the largest deficit over the entire effect prefix.
  const auto requirement=bscan(c,c.n,P2{0,0},CapacityRequirement{},[&](unsigned i) {
    const auto a=actions[i];
    if (a.op==cap::ADD) return P2{-1,1};
    if (a.op==cap::TAKE) return P2{a.value,0};
    return P2{a.matches && first_cancel[a.value]==i,0};
  },[](unsigned,P2){});
  const unsigned* retained=nullptr;
  if (requirement.b>c.F0) {
#if TC_CO_CAPACITY_PREVIEW_ROUNDS
    // Starting with every add retained, cancel releases can only disappear.
    // For fixed release bits, each add is f -> max(f-1,0). One translated
    // floor scan computes all actual keep bits under that release hypothesis.
    for (unsigned round=0;round<TC_CO_CAPACITY_PREVIEW_ROUNDS;++round) {
      const auto* guess=scratch.preview.retained[round%2];
      auto* next=scratch.preview.retained[1-round%2];
      bool changed=false;
      bscan(c,c.n,P2{0,LLONG_MIN},MaxPlus{},[&](unsigned i) {
        const auto a=actions[i];
        if (a.op==cap::ADD) return P2{-1,0};
        if (a.op==cap::TAKE) return P2{a.value,LLONG_MIN};
        return P2{first_cancel[a.value]==i && guess[a.value],LLONG_MIN};
      },[&](unsigned i,P2 before) {
        const bool keep=actions[i].op==cap::ADD && max(c.F0+before.a,before.b)>0;
        changed |= first_cancel[i]!=NONE && keep!=guess[i];
        next[i]=keep;
      });
      // Only producers referenced by owner cancels affect the next scan.
      if (!gor(c,changed)) { retained=next; break; }
    }
    if (!retained) return false;
    if (!c.gt) atomicAdd(&tc_capacity_resolved_drops,1ull);
#else
    return false;
#endif
  } else if (!c.gt) atomicAdd(&tc_capacity_all_retained,1ull);
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    const auto a=actions[i];
    if (a.op==cap::ADD) emit(i,!retained || retained[i]?cap::RETAINED:cap::DROPPED);
    else if (a.op==cap::CANCEL) {
      const auto removed=first_cancel[a.value];
      if (!a.matches || actions[a.value].op!=cap::ADD || (retained && !retained[a.value]) || removed<i)
        emit(i,cap::ABSENT);
      else emit(i,removed==i?cap::REMOVED:cap::OTHER_OWNER);
    }
  }
  return true;
}
#endif
#if TC_CB_TEST_AUTH_ROOT
__device__ bool tc_capacity_reference;
#endif

static __device__ __noinline__ bool capacity_trace(Ctx& c,uint32_t* fill_start,uint32_t k0,uint32_t& total) {
  auto& v=c.v;
  auto& scratch=*reinterpret_cast<CapacityWork*>(v.wcnt);
  const auto* ev=c.ev+c.base;
  const uint64_t first=c.positions[c.base];
  if (!first || first>ULLONG_MAX-c.n || c.n>cap::WIDTH) return false;
  if (!c.gt) v.sync[0]=0;
  gsync(c);
  bool bad=false;
#if TC_CO_CAPACITY_PREVIEW
  bool cross_tile_cancel=false;
#endif
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    const auto& x=ev[i];
    if (c.reasons[c.base+i]!=OK || c.positions[c.base+i]!=first+i || (x.op!=OP_LIMIT && x.op!=OP_CANCEL)) {
      bad=true; continue;
    }
    if (x.op==OP_CANCEL) {
      const unsigned tile=i/cap::TILE*cap::TILE;
#if TC_CO_CAPACITY_PREVIEW
      cross_tile_cancel |= x.target<first+tile;
      if (x.target<first || x.target>=first+i || ev[x.target-first].op!=OP_LIMIT) bad=true;
#else
      if (x.target<first+tile || x.target>=first+i || ev[x.target-first].op!=OP_LIMIT) bad=true;
#endif
    } else {
      const unsigned p=x.side==BID ? c.m->best_ask : c.m->best_bid;
      if (p!=NIL && (x.side==BID ? x.price>=p : x.price<=p)) atomicOr(v.sync,1u<<(x.side^1));
    }
  }
  if (gor(c,bad)) return false;
  const unsigned mask=v.sync[0];
  if (mask!=1 && mask!=2) return false;
  const unsigned side=mask==2 ? ASK : BID, price=side==ASK?c.m->best_ask:c.m->best_bid;
  const unsigned level=side*TICKS+price,b=v.seg[level],end=b+v.icnt[level];
  if (b==end) return false;
  const auto supply=bscan(c,end-b,P2{},Add{},[&](unsigned i){return P2{v.s[b+i],0};},
    [&](unsigned i,P2 before){v.end[b+i]=before.a+v.s[b+i];});
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    const auto& x=ev[i];
    if (x.op==OP_CANCEL) {
      const unsigned j=unsigned(x.target-first);
#if TC_CO_CAPACITY_PREVIEW
      scratch.event[i]={cap::CANCEL,j,x.side==ev[j].side && x.price==ev[j].price,x.account==ev[j].account};
#else
      scratch.event[i]={cap::CANCEL,j%cap::TILE,x.side==ev[j].side && x.price==ev[j].price,x.account==ev[j].account};
#endif
      v.cm[i]=v.ent_of_ev[j];
    } else {
      if (x.side==side && (side==ASK ? x.price<price : x.price>price)) bad=true;
      const bool take=x.side!=side && (side==ASK ? x.price>=price : x.price<=price);
      scratch.event[i]={take?cap::TAKE:cap::ADD,0,0,0};
    }
    v.cnt[i]=v.stock[i]=v.filled[i]=v.frees[i]=v.crem[i]=v.cres[i]=0;
    v.notional[i]=0;
  }
  if (gor(c,bad)) return false;
  const auto demand=bscan(c,c.n,P2{},Add{},[&](unsigned i){return P2{scratch.event[i].op==cap::TAKE?ev[i].qty:0,0};},
    [&](unsigned i,P2 before){v.X[i]=before.a+(scratch.event[i].op==cap::TAKE?ev[i].qty:0);});
  if (demand.a>supply.a || !co_margin_bound(c)) return false;
  for (unsigned i=c.gt;i<c.ne;i+=c.G) {
    if (v.ref[i]&STEP) v.s[i]=0;
    v.sp[i]=v.cons[i]=0; v.canc[i]=v.freed[i]=NONE;
    if (i>=b && i<end) {
      const unsigned long long finish=v.end[i],start=finish-v.s[i];
      v.cons[i]=unsigned(min(finish,(unsigned long long)demand.a)-min(start,(unsigned long long)demand.a));
      if (finish<=demand.a) v.freed[i]=lower(v.X,0,c.n,finish);
    }
  }
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    if (scratch.event[i].op!=cap::TAKE) continue;
    const unsigned long long d1=v.X[i],d0=d1-ev[i].qty;
    const unsigned m=upper(v.end,b,end,d0),last=lower(v.end,b,end,d1);
    v.cur[i]=m; v.cnt[i]=last-m+1; v.filled[i]=ev[i].qty; v.notional[i]=(unsigned long long)price*ev[i].qty;
    scratch.event[i].value=v.frees[i]=last-m+unsigned(v.end[last]==d1);
  }
  gsync(c);
  auto emit=[&](unsigned i,cap::Effect effect) {
    if (effect==cap::RETAINED) v.s[v.ent_of_ev[i]]=v.stock[i]=ev[i].qty;
    else if (effect==cap::DROPPED) v.crem[i]=1;
    else if (effect==cap::ABSENT) v.cres[i]=NOT_FOUND;
    else if (effect==cap::OTHER_OWNER) v.cres[i]=NOT_OWNER;
    else { v.canc[v.cm[i]]=i; v.crem[i]=ev[ev[i].target-first].qty; v.frees[i]=1; }
  };
#if TC_CO_CAPACITY_PREVIEW
  if (!capacity_preview(c,scratch,emit)) {
    if (gor(c,cross_tile_cancel)) return false;
    for (unsigned i=c.gt;i<c.n;i+=c.G)
      if (scratch.event[i].op==cap::CANCEL) scratch.event[i].value%=cap::TILE;
    gsync(c);
#else
  {
#endif
    cap::build(scratch.tree,scratch.event,c.n,CapacityGroup{c});
    cap::descend(scratch.tree,c.F0,CapacityGroup{c});
    for (unsigned t=c.gt;t<(c.n+cap::TILE-1)/cap::TILE;t+=c.G)
      cap::replay(scratch.event,c.n,t,scratch.tree.opening[cap::TILES+t],emit);
  }
  gsync(c);
  const auto count=bscan(c,c.n,P2{},Add{},[&](unsigned i){return P2{v.cnt[i],0};},
    [&](unsigned i,P2 before){v.opb[i]=uint32_t(before.a);fill_start[c.base+i]=k0+v.opb[i];});
  total=unsigned(count.a);
  for (unsigned f=c.gt;f<total;f+=c.G) {
    unsigned lo=0,hi=c.n;
    while (lo<hi) {
      const unsigned m=(lo+hi)/2;
      if (v.opb[m]+v.cnt[m]<=f) lo=m+1; else hi=m;
    }
    const unsigned i=lo, m=v.cur[i]+f-v.opb[i];
    const unsigned long long begin=v.end[m]-v.s[m], d1=v.X[i], d0=d1-ev[i].qty;
    c.fills[f]={v.pos[m],v.acct[m],price,unsigned(min(d1,v.end[m])-max(d0,begin)),0};
    v.fmaker[f]=m; v.ftaker[f]=i; v.ffree[f]=unsigned(v.freed[m]==i);
  }
  gsync(c);
  return true;
}
