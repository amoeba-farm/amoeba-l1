#pragma once
// Read in a C++ expression below, so it needs a value in every build (the 100k-scale build sets 1).
#ifndef TC_CB_LAZY_KEY_TABLES
#define TC_CB_LAZY_KEY_TABLES 0
#endif
// The execution job's admission, phase 3 of the engine's integration (P3):
//   TC_ADMIT_DIAG  diagnostics only: what one in-order admission costs, piece by piece (probe,
//                  for builds without TC_ADMIT_PAR), and the parallel admission's spans;
//   TC_ADMIT_PAR   the window's admission in parallel (off by default). The outcome, reason,
//                  position, receipt, nonce window, cursor and every other byte equal what
//                  auth::apply_with, one request after another with DeferredExecution, leaves.
//
// What admission reads and writes (protocol/auth.cuh apply_with, deferred execution): never the
// book or a balance (the trade is deferred; collateral is admitted by the walk, co_admits, in
// order). So the only dependencies between the requests of a window are:
//   - a request that changes the session table or a slot (a grant, a revocation, a slot control
//     request) or the market (an import): a BARRIER here, applied by apply_with itself, in order,
//     on the state the requests before it left;
//   - between the requests of one session (or, for root-signed cash requests, of one account's
//     root cursor): the nonce window, the retry ring entries they write;
//   - between all requests: the stream position (one more for each request applied) and, through
//     it, which ring slots are overwritten (a retry of an old receipt finds it only while its slot
//     has not been reused).
// A run is a stretch of requests with no barrier. For a run:
//   A  every request on its own lane: parse, the genesis, market and account checks, the session
//      found, the signature fact, the request hash, the retry ring's entry for its key (an index of
//      the run's starting ring, built in parallel);
//   B  one warp a chain (a session, or an account's root cursor), the chain's requests in stream
//      order: apply_with's retry, revocation and nonce rules on the chain's own window or cursor;
//      a ring entry's visibility, which needs the position, is assumed (every earlier request of
//      the run applied) and checked in C;
//   C  the positions (a prefix count of the applied), the assumptions checked; then results,
//      deferred trades, receipts and the state written at their positions.
// TC_CB_REFINE_RECEIPT_VISIBILITY lets B rerun using C's admitted prefix, with the same checks
// before any state writes.
// Exactness by fallback: anything the parallel form does not decide exactly (an assumption that
// proved wrong, two possible ring entries, a closed market's refusals, a state that is not
// consistent, a position near its end, a run longer than the ring) runs the run through
// apply_with in order instead, before anything was written. Counted (Work: fb_*).
#include "auth.cuh"
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
#include <cstdio>
#endif

namespace tc::parallel::wadmit {
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
TC_FN unsigned long long diag_now(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
#endif

#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG && !(defined(TC_ADMIT_PAR) && TC_ADMIT_PAR)
// ---- the in-order admission, piece by piece (diagnostics only) -------------------------------
// After the window (its results are final), thread 0 runs each piece of apply_with again for every
// request of the window, on the same memory, and counts its SM cycles: parse; the genesis,
// market, account and consistency checks; the session search; the signature fact; the request
// hash; the retry ring's scan (as the build makes it: with TC_S5C_RECEIPT_SKIP only for a nonce
// already used, i.e. an event not applied; its length the ring's count at that event); the nonce
// window's check and mark; the deferral's copies; the receipt and record writes. `cyc` is the
// admission loop itself, `ns` the same span on the global timer: the probe's pieces are read
// against it ("other": what the pieces do not cover: result = {}, calls, branches).
struct Diag {
  unsigned long long cyc,ns,piece[9],sink;
  auth::Receipt receipt;TxVector trade;uint8_t request[32];Outcome outcome;uint8_t pad[8];
};
static_assert(sizeof(Diag)%16==0,"grows by 16s");
template<uint32_t R,uint32_t S,uint32_t H,typename Out>
static __device__ __noinline__ void probe(const auth::State<R,S,H>* s,uint32_t receipts0,const auth::Genesis<R>* genesis,
    const auth::Request* requests,uint32_t begin,uint32_t count,const VerificationFact* facts,auth::Scratch* scratch,
    const Out* outputs,Diag* d) {
  uint32_t applied=0;unsigned long long sink=0;
  for(uint32_t i=begin;i<count;++i) {
    const auth::Request& rq=requests[i];auth::Parsed& p=scratch->parsed;
    unsigned long long t=clock64();
    const bool ok=auth::parse(rq.bytes,rq.length,p);
    d->piece[0]+=clock64()-t;
    if(!ok)continue;
    t=clock64();
    const bool fine=auth::equal(rq.bytes+32,auth::signing_chain(genesis->id),32)&&p.market==s->market.market&&p.account<R&&auth::consistent(*s);
    d->piece[1]+=clock64()-t;sink+=fine;
#if TC_MAKER_SLOTS
    const bool root=!auth::session_kind(p.kind);
#else
    const bool root=p.kind!=auth::TRADE;
#endif
    t=clock64();
    uint32_t session=S;
    for(uint32_t j=0;j<s->session_count;++j)if(s->sessions[j].account==p.account&&s->sessions[j].id==p.session){session=j;break;}
    d->piece[2]+=clock64()-t;
    t=clock64();
    {
      FactVerification v{facts[i]};
      if(root){const uint8_t* key=auth::root_key(*s,*genesis,p.account<R?p.account:0);
        sink+=v.verify(true,key?key:genesis->keys[p.account<R?p.account:0],rq.bytes,rq.length,p,*scratch);}
#if TC_CB_LAZY_KEY_TABLES
      else if(session<S)sink+=v.verify(false,s->sessions[session].key,rq.bytes,rq.length,p,*scratch,auth::lazy_table_if_hot(session,s->sessions[session].key));
#else
      else if(session<S)sink+=v.verify(false,s->sessions[session].key,rq.bytes,rq.length,p,*scratch,&s->sessions[session].table);
#endif
    }
    d->piece[3]+=clock64()-t;
    t=clock64();
    {
      Sha256 h;const uint8_t domain[32]="amoeba/tensor/request/v1";
      sha_init(&h);sha_update(&h,domain,32);sha_update(&h,rq.bytes,p.signed_len);sha_final(&h,d->request);
    }
    d->piece[4]+=clock64()-t;
    const bool was_applied=outputs[i].admission==auth::APPLIED;
    t=clock64();
#if TC_S5C_RECEIPT_SKIP
    const bool scan=!was_applied;
#else
    const bool scan=true;
#endif
    if(scan) {
      const uint32_t rc=receipts0+applied<H?receipts0+applied:H;
      for(uint32_t j=0;j<rc;++j) {
        const auto& old=s->receipts[j];
        if(old.account==p.account&&old.root==uint32_t(root)&&old.nonce==p.nonce&&(root||old.session==p.session)){sink+=j;break;}
      }
    }
    d->piece[5]+=clock64()-t;
    t=clock64();
    if(root){auth::Cursor c=s->roots[p.account<R?p.account:0];sink+=p.nonce<c.next;auth::consume(c);sink+=c.next;}
    else if(session<S){auth::NonceWindow w=s->sessions[session].nonce;sink+=auth::window_state(w,p.nonce);auth::window_use(w,p.nonce);sink+=w.top;}
    d->piece[6]+=clock64()-t;
    t=clock64();
    d->trade=p.trade;for(unsigned k=0;k<32;++k)d->request[k]=d->request[k]^uint8_t(k);
    d->outcome={};d->outcome.position=i;
    d->piece[7]+=clock64()-t;
    t=clock64();
    {
      auto& saved=d->receipt;saved={};saved.account=p.account;saved.root=root;saved.session=root?0:p.session;saved.nonce=p.nonce;
#if TC_COLLATERAL
      if (p.kind==auth::CASH) {
        saved.cash_op=p.trade.op;
      }
#endif
      for(unsigned k=0;k<32;++k)saved.request[k]=d->request[k];
      saved.result=outputs[i].result;for(unsigned k=0;k<32;++k)saved.result.history[k]=saved.result.trade.digest[k];
    }
    d->piece[8]+=clock64()-t;
    applied+=was_applied;
  }
  d->sink+=sink;
}
template<uint32_t H>
static __device__ __noinline__ void probe_line(const Diag* d,uint32_t count,uint32_t trades) {
  printf("TCA H=%u par=0 events=%u trades=%u cyc=%llu ns=%llu parse=%llu static=%llu sess=%llu verify=%llu hash=%llu ring=%llu"
         " nonce=%llu defer=%llu rec=%llu\n",H,count,trades,d->cyc,d->ns,d->piece[0],d->piece[1],d->piece[2],d->piece[3],d->piece[4],
         d->piece[5],d->piece[6],d->piece[7],d->piece[8]);
}
#endif

#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
#include "admit/work.cuh"
#include "admit/stage_a.cuh"
#include "lazy_receipts.cuh"

#include "admit/stage_b.cuh"
#include "admit/mixed.cuh"
#include "admit/window.cuh"
#endif
} // namespace tc::parallel::wadmit
