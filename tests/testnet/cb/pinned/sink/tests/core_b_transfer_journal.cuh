// The publisher owns the lane tips below. A private range reaches this code only
// at COMMIT promotion. Ordinary ranges take no journal allocation or receipt scan.
namespace transfer_journal {
struct Cursor { uint8_t tip[32]; uint64_t seq; unsigned __int128 atoms; };
__device__ Cursor cursor[xfer::CAP];
struct Record { uint8_t term[32]; uint64_t position; uint8_t old_tip[32], fact[xfer::FACT_BYTES]; };   // the fact took the pad
static_assert(sizeof(Record)==256 && offsetof(Record,fact)==72);
struct Segment {
  Segment* next;
  uint8_t node[32];
  uint64_t count;
  TC_FN Record* records() { return reinterpret_cast<Record*>(this+1); }
};
__device__ unsigned long long pending;
__device__ Segment* reading;
__device__ uint64_t published, acknowledged, last_out;
__device__ uint32_t failed;
__device__ volatile uint64_t* notice;

TC_FN void fail_archive() {
  failed=1;
  __threadfence_system();
  if (notice) { *notice=UINT64_MAX; __threadfence_system(); }
}

TC_FN void link(const uint8_t* prev,const uint8_t* f,uint8_t* tip) {
  const char domain[32]="amoeba/xfer/link/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,prev,32);
  sha_update(&h,f,xfer::FACT_BYTES); sha_final(&h,tip);
}
TC_FN void init(const MarketState& m) {
  for (unsigned i=0;i<xfer::count;++i) {
    const auto* l=xfer::lane(xfer::section(m),i);
    cursor[i].seq=xfer::read(l+40,8); cursor[i].atoms=xfer::wide(l+56);
    __builtin_memcpy(cursor[i].tip,l+88,32);
  }
}
TC_FN bool applied(const auth::Receipt& r) {
  return r.result.kind==auth::CASH && r.cash_op==OP_TRANSFER_OUT &&
         r.result.trade.status==STATUS_ACCEPTED && r.result.trade.notional;
}
TC_FN bool materialize(uint8_t* x,const auth::Receipt& r,Record& record) {
    const auto* meta=auth::cash_record(r);
    if (!meta) return false;
    unsigned d=xfer::peer(x,uint32_t(meta->dest));
    auto after=((unsigned __int128)meta->after_hi<<64)|meta->after_lo;
    if (d>=xfer::count || meta->seq-1!=cursor[d].seq || cursor[d].atoms+r.result.trade.notional!=after) {
      return false;
    }
    auto& c=cursor[d];
    __builtin_memcpy(record.term,committee.genesis,32); record.position=r.result.position;
    __builtin_memcpy(record.old_tip,c.tip,32);
    xfer::fact(record.fact,x,d,r.account,uint32_t(meta->dest>>32),meta->seq,r.result.trade.notional,after,meta->cash_id,
               meta->open_tag);
    link(c.tip,record.fact,c.tip); c.seq=meta->seq; c.atoms=after;
    return true;
}
__device__ bool replay_only;
template<typename St>
static __device__ __noinline__ void publish(const St& st,const Row& row) {
  if (!row.applied || st.market.last_out<=row.executed-row.applied) return;
  last_out=st.market.last_out;
  if (notice) { notice[1]=last_out; __threadfence_system(); }
  if (failed) return;
  if (st.market.executed!=row.executed || row.applied>XT::H) { fail_archive(); return; }
  const uint64_t begin=row.executed-row.applied;
  unsigned count=0;
  for (unsigned i=0;i<row.applied;++i) {
    const auto* r=auth::receipt_at(st,begin+i+1);
    if (!r) { fail_archive(); return; }
    count+=applied(*r);
  }
  if (!count) { fail_archive(); return; }
  auto* seg=static_cast<Segment*>(malloc(sizeof(Segment)+count*sizeof(Record)));
  if (!seg) { fail_archive(); return; }  // retain the certified bodies for materialization by replay
  seg->count=count; __builtin_memcpy(seg->node,row.node,32);
  auto* x=xfer::section(st.market);
  auto* output=seg->records();
  for (unsigned i=0;i<row.applied;++i) {
    const auto& r=st.receipts[(begin+i)%XT::H]; if (!applied(r)) continue;
    if (!materialize(x,r,*output++)) { free(seg); fail_archive(); return; }
  }
  for (unsigned d=0;d<xfer::count;++d) {
    auto* l=xfer::lane(x,d);
    if (!xfer::same(cursor[d].tip,l+88,32) || cursor[d].seq!=xfer::read(l+40,8) || cursor[d].atoms!=xfer::wide(l+56)) {
      free(seg); fail_archive(); return;
    }
  }
  auto head=atomicAdd(&pending,0ull);
  for (;;) {
    seg->next=reinterpret_cast<Segment*>(head); __threadfence();
    auto was=atomicCAS(&pending,head,reinterpret_cast<unsigned long long>(seg));
    if (was==head) break;
    head=was;
  }
  ++published;
  if (notice) { *notice=published; __threadfence_system(); }
}
// One consumer per sink. Reads can be retried until the host acknowledges the
// fsynced segment. The host never receives an address into the CUDA device heap.
extern "C" __global__ void tc_live_sink_transfer_journal(uint64_t* signal,uint64_t ack,uint32_t first,
                                                        uint32_t capacity,Record* out,uint64_t* info) {
  if (blockIdx.x || threadIdx.x) return;
  info[0]=failed; info[1]=0; info[2]=acknowledged;
  if (signal) { notice=signal; notice[1]=last_out; *notice=failed ? UINT64_MAX : published; __threadfence_system(); }
  if (ack && ack!=acknowledged) {
    if (!reading || ack!=acknowledged+1) { info[0]=2; return; }
    auto* old=reading; reading=old->next; free(old); acknowledged=ack;
  }
  if (!reading) {
    auto* stack=reinterpret_cast<Segment*>(atomicExch(&pending,0ull));
    while (stack) { auto* next=stack->next; stack->next=reading; reading=stack; stack=next; }
  }
  info[2]=acknowledged;
  if (!reading) return;
  info[1]=reading->count; __builtin_memcpy(info+3,reading->node,32);
  if (out && first<reading->count) {
    unsigned n=uint32_t(reading->count)-first; if (n>capacity) n=capacity;
    __builtin_memcpy(out,reading->records()+first,n*sizeof(Record));
  }
}
}
