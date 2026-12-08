// Private candidate; called only before co_verify/co_apply and all market-state writes.
namespace bilateral {
constexpr unsigned hot=100, width=8192;
__device__ unsigned mode, plan_count;
__device__ unsigned long long last_tail;
__device__ unsigned char plan[width];
__device__ unsigned long long counters[16];
extern "C" __global__ void tc_bilateral_control(unsigned m) {
 if(!threadIdx.x&&!blockIdx.x){mode=m;plan_count=0;if(!m)last_tail=0;for(unsigned i=0;i<16;++i)counters[i]=0;}
}
extern "C" __global__ void tc_bilateral_plan(const unsigned char* bits,unsigned n){
 const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n && i<width)plan[i]=bits[i];
 if(!i)plan_count=n;
}
extern "C" __global__ void tc_bilateral_stats(unsigned long long* out){
 unsigned i=threadIdx.x;if(i<16)out[i]=counters[i];
}
static __device__ __noinline__ bool refuse(Ctx& c,unsigned code){
 if(!c.gt)atomicAdd(counters+code,1ull);
 return false;
}
static __device__ __noinline__ bool trace(Ctx& c,uint32_t* fill_start,unsigned k0,unsigned& total) {
 auto& v=c.v;const auto* ev=c.ev+c.base;const unsigned n=c.n,gt=c.gt,G=c.G;
 if(!gt)atomicAdd(counters,1ull);
 const auto first=c.positions[c.base];
 if(!first || first>ULLONG_MAX-n || n>width || (mode==1 && plan_count!=n) || k0) return refuse(c,2);
 if(mode==2) {
   if(!gt) {
     const auto prior=atomicAdd(&last_tail,0ull);
     v.sync[8]=first<(1ull<<48) && (prior>>16)==first-1 ? unsigned(prior&65535u) : 0;
   }
   gsync(c);
 }
 bool bad=false,hot_cancel=false;
 if((c.m->best_bid!=NIL && c.m->best_bid>hot) || (c.m->best_ask!=NIL && c.m->best_ask<hot))return refuse(c,2);
 for(unsigned i=gt;i<n;i+=G){
  const auto& x=ev[i];v.uidx[i]=mode==2?((v.sync[8]>>(i%16))&1u):plan[i];
  if(c.reasons[c.base+i]!=OK || c.positions[c.base+i]!=first+i || v.uidx[i]>1 ||
     (x.op!=OP_CANCEL && x.op!=OP_LIMIT) || (x.side==BID?x.price>hot:x.price<hot))bad=true;
  if(x.op==OP_CANCEL){
   if(x.price==hot)hot_cancel=true;
   // The light native subset delegates opening cancels to the canonical path.
   if(x.target<first || x.target>=first+i || ev[x.target-first].op!=OP_LIMIT)bad=true;
  }
 }
 if(gor(c,hot_cancel))return refuse(c,3);
 if(gor(c,bad))return refuse(c,2);
 if(!co_margin_bound(c))return refuse(c,6);
 for(unsigned x=gt;x<c.ne;x+=G){v.sp[x]=v.cons[x]=0;v.canc[x]=v.freed[x]=NONE;}
 for(unsigned i=gt;i<n;i+=G){v.cnt[i]=v.filled[i]=v.frees[i]=v.stock[i]=v.cres[i]=v.crem[i]=0;v.notional[i]=0;}
 gsync(c);
 unsigned base[2],end[2];long long opening[2];
 for(unsigned side=0;side<2;++side){
  unsigned level=side*TICKS+hot;base[side]=v.seg[level];end[side]=v.seg[level+1];
  const unsigned b=base[side],nlevel=end[side]-b;
  auto quantity=[&](unsigned j)->unsigned {unsigned x=b+j,r=v.ref[x];if(!(r&STEP))return v.s[x];unsigned i=r&~STEP;return v.uidx[i]?0:ev[i].qty;};
  bscan(c,nlevel,P2{},Add{},[&](unsigned j){return P2{quantity(j),0};},
      [&](unsigned j,P2 pre){v.end[b+j]=pre.a+quantity(j);});
  gsync(c);
  unsigned initial=v.icnt[level];opening[side]=initial?static_cast<long long>(v.end[b+initial-1]):0;
 }
 bscan(c,n,P2{},Add{},[&](unsigned i){
    const auto& e=ev[i];long long q=e.op==OP_LIMIT && e.price==hot && !v.uidx[i]?e.qty:0;
    return P2{e.side==BID?q:0,e.side==ASK?q:0};
  },[&](unsigned i,P2 pre){v.a[i]=opening[BID]+pre.a;v.L[i]=opening[ASK]+pre.b;});
 gsync(c);
 bool takes_and_drops=false;
 for(unsigned i=gt;i<n;i+=G){
  const auto& x=ev[i];
  if(x.op!=OP_LIMIT)continue;
  const unsigned side=x.side^1;const unsigned b=base[side],e=end[side];
  unsigned filled=0;unsigned long long d0=0;
  if(x.price==hot){
   const unsigned long long buy=v.a[i],sell=v.L[i];
   const auto own=x.side==BID?buy:sell,opp=x.side==BID?sell:buy;
   const auto outstanding=opp>own?opp-own:0;filled=unsigned(min((unsigned long long)x.qty,outstanding));
   d0=opp-outstanding;
  }
  if(v.uidx[i] && filled)takes_and_drops=true;
  const unsigned rem=x.qty-filled;
  v.stock[i]=v.uidx[i]?0:rem;v.s[v.ent_of_ev[i]]=v.stock[i];v.crem[i]=v.uidx[i]?1:0;
  v.filled[i]=filled;v.notional[i]=(unsigned long long)filled*hot;v.X[i]=d0;
  v.cur[i]=filled?upper(v.end,b,e,d0):e;
  const unsigned last=filled?lower(v.end,b,e,d0+filled)+1:e;v.tlo[i]=last;
  for(unsigned me=v.cur[i];me<last;++me){
   const auto s=me==b?0ull:v.end[me-1],f=v.end[me];if(s==f)continue;
   const auto q=min(d0+filled,f)-max(d0,s);
   if(q){++v.cnt[i];if(f<=d0+filled)++v.frees[i];}
  }
 }
 if(gor(c,takes_and_drops))return refuse(c,4);
 for(unsigned i=gt;i<n;i+=G)if(ev[i].op==OP_CANCEL){
  const auto& x=ev[i];const unsigned j=x.target-first;const auto& prev=ev[j];unsigned me=v.ent_of_ev[j];v.cm[i]=me;
  if(v.stock[j] && x.side==prev.side && x.price==prev.price && x.account==prev.account)atomicMin(&v.canc[me],i);
 }
 gsync(c);
 for(unsigned i=gt;i<n;i+=G)if(ev[i].op==OP_CANCEL){
  const auto& x=ev[i];const unsigned j=x.target-first;const auto& prev=ev[j];const unsigned removed=v.canc[v.cm[i]];
  if(!v.stock[j] || x.side!=prev.side || x.price!=prev.price || removed<i)v.cres[i]=NOT_FOUND;
  else if(x.account!=prev.account)v.cres[i]=NOT_OWNER;
  else {v.crem[i]=v.stock[j];v.frees[i]=1;}
 }
 // Stock can only be accepted if its actual position has a free slot after
 // that order's maker releases. A failed candidate has modified only scratch.
 gsync(c);
 bscan(c,n,P2{},Add{},[&](unsigned i){return P2{(long long)v.frees[i]-(v.stock[i]?1:0),0};},
  [&](unsigned i,P2 before){
    const long long available=(long long)c.F0+before.a+v.frees[i];
    const bool rem=ev[i].op==OP_LIMIT && ev[i].qty>v.filled[i];
    if(available<0 || available>ORDERS || bool(v.uidx[i])!=(rem && !available))bad=true;
  });
 if(gor(c,bad))return refuse(c,5);
 const auto ftotal=bscan(c,n,P2{},Add{},[&](unsigned i){return P2{v.cnt[i],0};},
  [&](unsigned i,P2 before){v.opb[i]=before.a;fill_start[c.base+i]=k0+before.a;});
 if(ftotal.a>ORDERS+n)return refuse(c,7);
 total=unsigned(ftotal.a);
 for(unsigned i=gt;i<n;i+=G){
   if(!v.cnt[i])continue;
   const unsigned b=base[ev[i].side^1];unsigned at=v.opb[i];const auto d0=v.X[i],d1=d0+v.filled[i];
   for(unsigned me=v.cur[i];me<v.tlo[i];++me){
    auto s=me==b?0ull:v.end[me-1],f=v.end[me];if(s==f)continue;
    auto q=unsigned(min(d1,f)-max(d0,s));if(!q)continue;
    c.fills[k0+at]={v.pos[me],v.acct[me],hot,q,0};v.fmaker[at]=me;v.ftaker[at]=i;v.ffree[at]=f<=d1;
    atomicAdd(&v.cons[me],q);if(f<=d1)v.freed[me]=i;++at;
   }
 }
 gsync(c);
 if(!gt){atomicAdd(counters+1,1ull);atomicAdd(counters+8,(unsigned long long)n);atomicAdd(counters+9,(unsigned long long)total);}
 return true;
}
// A previous result is an untrusted candidate, including if it was computed
// in a private preview. Position-tagged atomic storage makes competing hints
// harmless; all economic, slot and shape guards revalidate the local mask.
static __device__ void remember(Ctx& c, const Outcome* out) {
 if(mode!=2 || c.gt || c.n<16)return;
 auto end=c.positions[c.base+c.n-1];if(end>=(1ull<<48))return;
 unsigned bits=0;
 for(unsigned j=0;j<16;++j) {
   const auto& o=out[c.base+c.n-16+j];
   if(o.reason==REMAINDER_DROPPED)bits|=1u<<j;
 }
 atomicExch(&last_tail,(end<<16)|bits);
}

}
