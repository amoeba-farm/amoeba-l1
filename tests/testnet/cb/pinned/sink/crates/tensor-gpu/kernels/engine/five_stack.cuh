// Fixed-five stack interfaces for already admitted physical operations.
// Leaves emit both historical push-next links and physical identities per op.
// File is included inside the existing engine namespace, only in private builds.
namespace five_stack {
constexpr uint32_t old = 0x80000000u, link = 0x40000000u, index = 0x3fffffffu;
struct Node {
  uint16_t need, rise;
  uint32_t cut, count, prefix[5];
};
static_assert(sizeof(Node)==32);

__device__ uint32_t mode;
__device__ uint32_t sample_count;
__device__ unsigned long long samples[2048][8];
extern "C" __global__ void tc_stack_enable(uint32_t setting) {
  mode=setting;
  sample_count=0;
}
extern "C" __global__ void tc_stack_samples(unsigned long long* out) {
  if (!threadIdx.x && !blockIdx.x) out[0]=sample_count;
  for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(2048u,sample_count)*8u;i+=blockDim.x*gridDim.x)
    out[1+i]=samples[i/8][i%8];
}

extern "C" __global__ void tc_stack_engagement(unsigned long long* out) {
  if (threadIdx.x || blockIdx.x) return;
  unsigned tried=sample_count,bound=0,refused=0;
  unsigned long long operations=0;
  for (unsigned i=0;i<min(2048u,tried);++i) {
    bound+=samples[i][3]!=0;refused+=samples[i][4]!=0;
    if (samples[i][3]) operations+=samples[i][2];
  }
  out[0]=tried;out[1]=bound;out[2]=refused;out[3]=operations;
}

TC_FN unsigned at(const Node& n,unsigned ref) {
  if ((ref&~index)!=old) return ref;
  unsigned k=ref&index;
  return k<n.count?n.prefix[k]:old|(n.cut+k-n.count);
}

TC_FN Node finish(unsigned need,unsigned rise,unsigned cut,const unsigned* p,unsigned n,unsigned* failed) {
  while (n && cut && p[n-1]==(old|(cut-1))) { --n; --cut; }
  Node out{};
  if (n>5 || (mode==2 && n>4)) { atomicOr(failed,1u);return out; }
  out.need=need;out.rise=rise;out.cut=cut;out.count=n;
  for (unsigned i=0;i<n;++i) out.prefix[i]=p[i];
  return out;
}

TC_FN Node join(const Node& a,const Node& b,unsigned* failed) {
  unsigned p[10],n=0;
  for (unsigned i=0;i<b.count;++i) p[n++]=at(a,b.prefix[i]);
  for (unsigned i=b.cut;i<a.count;++i) p[n++]=a.prefix[i];
  const unsigned cut=a.cut+(b.cut>a.count?b.cut-a.count:0);
  const unsigned need=max(unsigned(a.need),a.cut+(b.need>a.count?b.need-a.count:0));
  const unsigned rise=unsigned(max(int(a.rise),int(a.count)-int(a.cut)+int(b.rise)));
  return finish(need,rise,cut,p,n,failed);
}

TC_FN unsigned absolute(const View& v,const Node& pre,unsigned ref,unsigned opening,bool allow_end,bool& bad) {
  unsigned bound=at(pre,ref);
  if ((bound&~index)!=old) return bound;
  const unsigned i=bound&index;
  if (i<opening) return v.F[i];
  if (!allow_end || i!=opening) bad=true;
  return NIL;
}

TC_FN unsigned resolve(const View& v,unsigned ref,unsigned before,bool empty_ok,bool& bad) {
  // Bound pointer follows on arbitrary scripts. Refuse and rerun the original
  // allocator on a long chain, including when a remaining link has valid shape.
  unsigned hops=0;
  while ((ref&~index)==link && hops<16) {
    unsigned prior=ref&index;
    if (prior>=before || v.okind[prior]) { bad=true;return NIL; }
    before=prior;ref=unsigned(v.E[prior]);++hops;
  }
  if (ref>=ORDERS && !(empty_ok && ref==NIL)) bad=true;
  return ref;
}

static __device__ __noinline__ bool bind(Ctx& c,unsigned ops,unsigned& head,unsigned& refused) {
  View& v=c.v;
  const unsigned leaves=c.n/16;
  if (c.n%16 || !leaves || (leaves & (leaves-1)) || leaves>512 ||
      sizeof(Node)*4*leaves>2*sizeof(int)*v.P2size) { refused=2;return false; }
  auto tree=reinterpret_cast<Node*>(v.tree);
  auto prefix=tree+2*leaves;
  unsigned* fail=v.sync+9;
  if (!c.gt) *fail=0;
  gsync(c);
  for (unsigned tile=c.gt;tile<leaves;tile+=c.G) {
    const unsigned first=v.opb[tile*16];
    const unsigned end=tile+1==leaves?ops:v.opb[(tile+1)*16];
    if (end-first>32) { atomicOr(fail,2u);tree[leaves+tile]=Node{};continue; }
    unsigned p[32],top=0,cut=0,rise=0;
    for (unsigned k=first;k<end;++k) {
      const unsigned prev=top?p[top-1]:old|cut;
      if (v.okind[k]) {
        const unsigned maker=v.ref[v.oent[k]];
        unsigned freed=maker;
        if (maker&STEP) {
          const unsigned event=maker&~STEP;
          const unsigned id=v.opb[event]+v.frees[event];
          if (id>=k || v.okind[id]) { atomicOr(fail,4u);freed=0; }
          else freed=id<first?link|id:v.oval[id];
        }
        v.onext[k]=prev;v.oval[k]=freed;p[top++]=freed;
      } else {
        v.oval[k]=prev;
        if (top) --top;else ++cut;
      }
      if (top>cut) rise=max(rise,top-cut);
    }
    unsigned ordered[32];
    for (unsigned j=0;j<top;++j) ordered[j]=p[top-1-j];
    tree[leaves+tile]=finish(cut,rise,cut,ordered,top,fail);
  }
  gsync(c);
  if (c.blk==0) {
    for (unsigned size=leaves/2;size;size/=2) {
      for (unsigned j=threadIdx.x;j<size;j+=blockDim.x) {
        const unsigned i=size+j;tree[i]=join(tree[2*i],tree[2*i+1],fail);
      }
      __syncthreads();
    }
    if (!threadIdx.x) {
      prefix[1]=Node{};
      if (tree[1].need>c.F0 || c.F0>ORDERS || tree[1].rise>ORDERS-c.F0) atomicOr(fail,8u);
    }
    __syncthreads();
    for (unsigned size=1;size<leaves;size*=2) {
      for (unsigned j=threadIdx.x;j<size;j+=blockDim.x) {
        const unsigned i=size+j;prefix[2*i]=prefix[i];prefix[2*i+1]=join(prefix[i],tree[2*i],fail);
      }
      __syncthreads();
    }
  }
  gsync(c);
  refused=__ldcg(fail);
  if (refused) return false;
  bool bad=false;
  for (unsigned i=c.gt;i<c.n;i+=c.G) {
    const unsigned first=v.opb[i],end=i+1==c.n?ops:v.opb[i+1];
    const Node& pre=prefix[leaves+i/16];
    for (unsigned k=first;k<end;++k) {
      v.E[k]=int(absolute(v,pre,v.oval[k],c.F0,false,bad));
      if (v.okind[k]) v.onext[k]=absolute(v,pre,v.onext[k],c.F0,true,bad);
    }
  }
  gsync(c);
  for (unsigned k=c.gt;k<ops;k+=c.G) {
    v.oval[k]=resolve(v,unsigned(v.E[k]),k,false,bad);
    if (v.okind[k]) v.onext[k]=resolve(v,v.onext[k],k,true,bad);
  }
  if (!c.gt) {
    const Node& total=tree[1];
    const unsigned depth=c.F0-total.cut+total.count;
    v.E[ops]=int(depth);
    if (depth) head=resolve(v,absolute(v,total,old,c.F0,false,bad),ops,false,bad);
  }
  if (gor(c,bad)) {refused=16;return false;}
  return true;
}
}
