#pragma once
#include "auth.cuh"
#if (defined(TC_ADMIT_PAR) && TC_ADMIT_PAR) || (defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG)
#include "admit.cuh"
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
#include <cstdio>
#endif
#include "resting_prefix.cuh"
#if defined(TC_BOOK_PAR) && TC_BOOK_PAR
#if !(defined(TC_ADMIT_PAR) && TC_ADMIT_PAR) || !TC_S5A_WALK
#error "TC_BOOK_PAR is for the parallel admission's S5a walk path (book_check.cuh)"
#endif
#include "book_check.cuh"
#define TC_BOOK_PAR_ON 1
#else
#define TC_BOOK_PAR_ON 0
#endif
#if defined(TC_END_GRID) && TC_END_GRID && !((defined(TC_ADMIT_PAR) && TC_ADMIT_PAR) && TC_S5A_WINDOW && TC_S5A_WALK)
#error "TC_END_GRID: the S5a window with the parallel admission (wadmit::copy_words)"
#endif
#if defined(TC_END_DIAG) && TC_END_DIAG && !((defined(TC_END_GRID) && TC_END_GRID) && (defined(TC_WALK_DIAG) && TC_WALK_DIAG))
#error "TC_END_DIAG needs TC_END_GRID and TC_WALK_DIAG"
#endif
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR && !((defined(TC_BOOK_PAR) && TC_BOOK_PAR) && (defined(TC_ENGINE) && TC_ENGINE))
#error "TC_INDEX_PAR builds the engine's index from TC_BOOK_PAR's map"
#endif
#if defined(TC_BOOK_DIAG) && TC_BOOK_DIAG && !(defined(TC_WALK_DIAG) && TC_WALK_DIAG)
#error "TC_BOOK_DIAG prints with the TCW lines (TC_WALK_DIAG)"
#endif

namespace tc::parallel {
template<uint32_t R,uint32_t S,uint32_t H> struct PrefixOutput {
#if TC_S5A_WINDOW
  // S5a: no state per output; the window's end state is written once (execute_prefixes `end`).
#else
  auth::State<R,S,H> state;
#endif
  auth::Result result;
  auth::Admission admission;
  uint8_t hash[32];
  uint32_t error;
};
template<uint32_t R,uint32_t S,uint32_t H,typename Group=BlockGroup>
TC_FN void copy_authority(const auth::State<R,S,H>& from,auth::State<R,S,H>& to,Group group={}) {
  for(unsigned i=group.rank();i<R;i+=group.size())to.roots[i]=from.roots[i];
  for(unsigned i=group.rank();i<S;i+=group.size())to.sessions[i]=from.sessions[i];
  for(unsigned i=group.rank();i<H;i+=group.size())to.receipts[i]=from.receipts[i];
  for(unsigned i=group.rank();i<32;i+=group.size())to.history[i]=from.history[i];
  auth::copy_pending(from,to,group);
  if(!group.rank()){to.session_count=from.session_count;to.receipt_count=from.receipt_count;to.transcript=from.transcript;}
}
#if !TC_UNIFIED
// (TC_UNIFIED: the tentative prefixes over MarketState copies; not ported.)
// One authority pass and one matching pass for the entire ready window. Full
// intermediate states are still needed by the unchanged receipt/commitment
// format, but requests are never replayed independently for each prefix.
template<uint32_t R,uint32_t S,uint32_t H> struct PrefixWork {
  auth::State<R,S,H> authority;
  MarketState market;
#if TC_S5A_WINDOW
  // S5a: the one market a run is checked on (through_prefixes) or a resting
  // span builds (resting_prefixes), in place of a market per output.
  MarketState spare;
#endif
#if TC_S5A_WALK
  // S5a: the batched walk's fills and outcomes (walk.cuh).
  alignas(16) WalkWork<H> walk;
#endif
  ScanWork<H,64> scan;
#if TC_FORMAT_B
  TxVector trades[H];
  // Format B: each trade's request hash, which its leaf binds (DeferredExecution).
  uint8_t requests[H][32];
  uint64_t positions[H],event_positions[H];
#else
  TxVector trades[H];
  uint64_t positions[H],event_positions[H];
#endif
  uint32_t trade_to_event[H],event_trades[H],trade_count;
  // Per-prefix liveness scratch of the resting lane.
  uint32_t taken[H][ORDERS];
  uint32_t begin,end,error,resting,structure;
  uint64_t segments[6],applications,matched,singletons;
  unsigned long long resting_windows,resting_events,resting_levels,resting_sm_mask[8];
  // State roots of this window: how many, how many hashed the whole market,
  // and thread time spent in them. Diagnostic only.
  unsigned long long roots,rebuilt_roots,root_cycles;
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS
  // M8 (walk_slots_window): the position after a run's admission; an import in the window.
  uint64_t slots_executed;uint32_t slots_imports,slots_runs;
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  // Diagnostics only (TC_WALK_DIAG; never read by a rule): the window's spans in ns of the
  // global timer (0 start, 1 copies done, 2 admission done, 3 walk + outputs done, 4 records
  // done, 5 end state done), its walk's and its engine's spans (walk.cuh, engine/window.cuh).
  unsigned long long diag_t[8],diag_walk,diag_leaves,diag_engine[12];
#endif
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  // P3: the parallel admission's scratch (admit.cuh); scheduling only.
  alignas(16) wadmit::Work<R,S,H> admit;
#elif defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
  // P3 diagnostics: the in-order admission's pieces (admit.cuh probe).
  alignas(16) wadmit::Diag admit_diag;
#endif
};
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
TC_FN unsigned long long walk_diag_now(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
// One line a window (rank 0), read by the run's log: "TCW" then the counts and spans, ns.
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void walk_diag_line(const PrefixWork<R,S,H>& w,uint32_t count,uint32_t path) {
  const unsigned long long* t=w.diag_t;const unsigned long long* e=w.diag_engine;
#if defined(TC_ENGINE) && TC_ENGINE
  const uint32_t lane=w.walk.engine.words[1],tried=w.walk.engine.words[4],conv=w.walk.engine.words[3];
#else
  const uint32_t lane=0,tried=0,conv=0;
#endif
  printf("TCW H=%u path=%u events=%u trades=%u fills=%u lane=%u tried=%u conv=%u copy=%llu adm=%llu walk=%llu leaves=%llu"
         " out=%llu rec=%llu end=%llu val=%llu setup=%llu swalk=%llu store=%llu cls=%llu cont=%llu ser=%llu scr=%llu"
         " conv_ev=%llu ser_ev=%llu idx=%llu\n",H,path,count,w.trade_count,w.walk.fill_count,lane,tried,conv,t[1]-t[0],t[2]-t[1],
         w.diag_walk,w.diag_leaves,t[3]-t[2]-w.diag_walk-w.diag_leaves,t[4]-t[3],t[5]-t[4],e[0],e[1],e[2],e[3],e[4],e[5],e[6],e[7],
         e[8],e[9],e[10]);
}
// The walk's and engine's spans of the window just walked, added to the window's.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN void walk_diag_take(PrefixWork<R,S,H>& w) {
  w.diag_walk+=w.walk.diag_walk;w.diag_leaves+=w.walk.diag_leaves;
#if defined(TC_ENGINE) && TC_ENGINE
  for(unsigned i=0;i<12;++i)w.diag_engine[i]+=w.walk.engine.diag[i];
#endif
}
#define TC_WALK_DIAG_T(i) do{if(!grid.rank())w.diag_t[i]=walk_diag_now();}while(0)
#endif

// One run of the window through its cancels (through.cuh), and the market
// after each of its events. The first warp scans: it reads w.market and records
// every outcome and fill. Then every block builds its own prefixes: it copies
// the market the run began on and replays the run up to its event, checking
// each event against the book the way tc takes it before applying it, write
// for write as tc would. Meanwhile one thread chains the transcript digests.
// Nothing is copied or validated per cancel, and w.market is advanced in place.
// On return w.scan.run.reason is zero, or says why nothing here counts and the
// run goes to tc::apply_event one event at a time: a fill row was full, or a
// replay did not agree with the scan.
template<uint32_t R,uint32_t S,uint32_t H>
__device__ __noinline__ void through_prefixes(PrefixWork<R,S,H>& w,PrefixOutput<R,S,H>* outputs,GridGroup grid) {
  auto& scan=w.scan;auto& t=scan.run;
  if(grid.rank()<THROUGH_LANES)through_scan(w.market,w.trades,w.positions,scan,grid.rank());
  // The scan may end its run early, never late and never at its beginning
  // (w.begin and w.end are the planned run, which the scan cannot write).
  // Anything else refuses the scan, and tc takes the planned run.
  if(!grid.rank()&&(t.begin!=w.begin||t.end<=w.begin||t.end>w.end)){t.begin=w.begin;t.end=w.end;t.reason=SCAN_UNSUPPORTED;}
  grid.sync(); // the scan's records are complete before any block replays them
  if(t.reason!=SCAN)return;
  if(t.full){if(!grid.rank())t.reason=SCAN_FILL_SCRATCH;grid.sync();return;}
  const unsigned begin=t.begin,count=t.end-begin;
  if(grid.rank()==1) {
#if TC_FORMAT_B
    // This runs beside the replays: an outcome it cannot hash refuses the scan.
    for(unsigned e=begin;e<t.end;++e)if(!through_seal(w.requests[e],w.trades[e],e,scan)){atomicExch(&t.refused,1u);break;}
#else
    uint8_t digest[32];for(unsigned j=0;j<32;++j)digest[j]=w.market.digest[j];
    // This runs beside the replays: an outcome it cannot hash refuses the scan.
    for(unsigned e=begin;e<t.end;++e)if(!through_seal(digest,w.trades[e],e,scan)){atomicExch(&t.refused,1u);break;}
#endif
  }
#if TC_S5A_WINDOW
  // S5a: the run is checked once, on one spare market (block 0), in place of a
  // market built per prefix: the same replays in the same order, so the same refusal.
  uint32_t rested[THROUGH_LANES];
  if(!threadIdx.x)for(auto& slot:rested)slot=NIL;
  if(!blockIdx.x) {
    copy_market(w.market,w.spare,BlockGroup{});
    __syncthreads();
    if(!threadIdx.x)for(unsigned e=0;e<count;++e) {
      uint32_t found;
      if(!through_agrees(w.spare,w.trades,w.positions,begin+e,scan,rested,found)){atomicExch(&t.refused,1u);break;}
      through_apply(w.spare,w.trades,w.positions,begin+e,scan,rested,found);
    }
    __syncthreads();
  }
  grid.sync(); // the run is checked, every digest chained
#else
  uint32_t rested[THROUGH_LANES];unsigned replayed=0;bool agreed=true;
  if(!threadIdx.x)for(auto& slot:rested)slot=NIL;
  const MarketState* source=&w.market;
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    auto& m=outputs[w.trade_to_event[begin+i]].state.market;
    copy_market(*source,m,BlockGroup{});
    __syncthreads();
    if(!threadIdx.x)for(;agreed&&replayed<=i;++replayed) {
      uint32_t found;
      if(!through_agrees(m,w.trades,w.positions,begin+replayed,scan,rested,found)){agreed=false;atomicExch(&t.refused,1u);break;}
      through_apply(m,w.trades,w.positions,begin+replayed,scan,rested,found);
    }
    __syncthreads();
    source=&m;
  }
  grid.sync(); // every prefix is built, every digest chained
#endif
  if(t.refused){if(!grid.rank())t.reason=SCAN_UNSUPPORTED;grid.sync();return;}
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    if(threadIdx.x)continue;
    auto& out=outputs[w.trade_to_event[begin+i]];
#if TC_FORMAT_B
    out.result.trade=scan.outcomes[begin+i];
#else
    out.result.trade=scan.outcomes[begin+i];
    for(unsigned j=0;j<32;++j)out.state.market.digest[j]=scan.outcomes[begin+i].digest[j];
#endif
  }
  if(!grid.rank()) {
    // The window's own market moves to the end of the run the same way.
    for(auto& slot:rested)slot=NIL;
    for(unsigned e=begin;e<t.end;++e) {
      uint32_t found;
      if(!through_agrees(w.market,w.trades,w.positions,e,scan,rested,found)){w.error=1;break;}
      through_apply(w.market,w.trades,w.positions,e,scan,rested,found);
    }
#if TC_FORMAT_B
  }
#else
    for(unsigned j=0;j<32;++j)w.market.digest[j]=scan.outcomes[t.end-1].digest[j];
  }
#endif
  grid.sync();
}

#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS
#if !(TC_MAKER_SLOTS || TC_SETTLEMENT)
#error "TC_S5A_WALK_SLOTS is the walk of the slots and settlement builds"
#endif
#if !(TC_S5A_WINDOW && TC_S5A_WALK && TC_FORMAT_B)
#error "TC_S5A_WALK_SLOTS needs TC_S5A_WINDOW, TC_S5A_WALK and TC_FORMAT_B"
#endif
// M8: the slots and settlement builds on
// the walk (and so on the engine with TC_ENGINE). The scalar path below applies the window
// one request at a time with auth::apply_with on one working state; this does the same
// admission, in the same order, on the same state, but defers each trade (DeferredExecution)
// and walks the deferred trades of a run together (walk.cuh, with the slot rules there).
// A run ends before any request that may write the book or the bank other than a trade: a
// slot control request (it pulls quotes) or an import (it may empty the book, settle,
// or set the oracle). That request is applied by the scalar path on the state the walk left,
// so it sees every earlier trade executed, as it does today. Admission never reads the book
// (signatures, sessions, nonces, receipts, the phase; a closed market's refusal takes its
// position and its outcome from the request alone: settle::refuse_closed), so deferring the
// trades of a run changes no admission. Then, as the deferred path does: the transcript and
// receipts recorded again in stream order with the real outcomes (retries answered from
// them), and the kept trees derived by comparing the parent and end states (after an import:
// reset, as the import leaves them). Kept trees are bookkeeping only (never hashed).
// Since 30 November (coordinator's review M1): KEY and OPEN (kinds 11, 10) write neither the book nor the bank
// (the pending keys, a root cursor, a slot's key), so they end no run here: the admission takes them in order
// (admit.cuh), as it does grants. A kind-12 request ends the run only when it would apply on `s` (the state the
// run starts from): one apply_with refuses (bridge_chain.cuh deposit_refusal) changes nothing and stays in the
// run, so junk of kind 12 no longer splits every run.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN bool walk_slots_barrier(const auth::Request& r,const auth::State<R,S,H>& s,const auth::Genesis<R>& genesis,
                              auth::Scratch& scratch) {
#if TC_SETTLEMENT
  if(settle::is_import(r.bytes,r.length))return true;
#endif
  if(r.length<104)return false;  // parse refuses it: nothing changes
  const uint32_t kind=auth::read32(r.bytes+64);
#if TC_COLLATERAL && TC_FORMAT_B
  if(kind==12u) {  // a bridge deposit (bridge_chain.cuh): the scalar admission, alone, when it applies
    const auto refused=auth::deposit_refusal(s,genesis,r.bytes,r.length,scratch);
    return refused==auth::APPLIED||refused==auth::CORRUPT_STATE;
  }
#if TC_SPOT
  if(kind==23u) {  // a spot market's observed AMBA (bridge_chain.cuh): as kind 12
    const auto refused=auth::deposit_refusal(s,genesis,r.bytes,r.length,scratch);
    return refused==auth::APPLIED||refused==auth::CORRUPT_STATE;
  }
#endif
#if TC_WORM_VM
  if(kind==23u) {  // WORM_FUND (worm/worm_vm_fund.cuh): as kind 12
    const auto refused=auth::fund_refusal(s,genesis,r.bytes,r.length,scratch);
    return refused==auth::APPLIED||refused==auth::CORRUPT_STATE;
  }
#endif
#else
  (void)s;(void)genesis;(void)scratch;
  if(kind==12u)return true;
#endif
  if(kind==auth::GRANT||kind==auth::REVOKE||kind==auth::TRADE||kind==auth::KEY||kind==auth::OPEN)return false;
#if TC_COLLATERAL
#if TC_MARKET_TRANSFER
  if(auth::transfer_barrier(r.bytes,r.length))return true;
#endif
  if(kind==auth::CASH)return false;  // a deposit or withdraw: the walk's do_cash
#endif
#ifdef TC_BREAK_WALK_SLOTS_BARRIER
  return false;  // broken build (M8 prediction W4): slot requests admitted inside a run
#else
  return true;
#endif
}
template<uint32_t R,uint32_t S,uint32_t H>
__device__ __noinline__ bool walk_slots_window(const auth::State<R,S,H>& parent,const auth::Genesis<R>& genesis,
    const auth::Request* requests,uint32_t count,PrefixOutput<R,S,H>* outputs,PrefixWork<R,S,H>& w,
    const VerificationFact* facts,auth::Scratch* scratch,GridGroup grid,auth::State<R,S,H>& end) {
#if TC_MAKER_SLOTS
  if(parent.slot_capacity<ORDERS)return false;  // walk.cuh rule 4: the scalar path
#endif
  auth::copy_state(parent,end,grid);grid.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(1);
#endif
  if(!grid.rank()){w.begin=0;w.slots_imports=0;w.slots_runs=0;}
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  if(!grid.rank())wadmit::work_reset(w.admit);
#endif
  grid.sync();
  for(;;) {
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
    // P3: the run's admission in parallel (admit.cuh), on the same state, to the same bytes.
    if(!grid.rank()){w.trade_count=0;w.end=count;}
    grid.sync();
    for(uint32_t j=w.begin+grid.rank();j<count;j+=grid.size())if(walk_slots_barrier(requests[j],end,genesis,scratch[j]))atomicMin(&w.end,j);
    grid.sync();
    {
      const uint32_t from=*reinterpret_cast<volatile uint32_t*>(&w.begin),to=*reinterpret_cast<volatile uint32_t*>(&w.end);
      wadmit::window<false>(&end,&genesis,requests,from,to,outputs,&w,facts,scratch,grid);
    }
    if(!grid.rank())w.slots_executed=end.market.executed;
#else
    if(!grid.rank()) {
      w.trade_count=0;uint32_t j=w.begin;
      for(;j<count&&!walk_slots_barrier(requests[j],end,genesis,scratch[0]);++j) {
        auto& out=outputs[j];FactVerification fact{facts[j]};DeferredExecution<PrefixWork<R,S,H>> execution{w,j};
        out.admission=auth::apply_with(end,genesis,requests[j].bytes,requests[j].length,out.result,scratch[0],fact,execution);
        for(unsigned k=0;k<32;++k)out.hash[k]=0;
        ++w.applications;
      }
      w.end=j;w.slots_executed=end.market.executed;
    }
#endif
    grid.sync();
    const uint32_t trades=*reinterpret_cast<volatile uint32_t*>(&w.trade_count);
    if(trades) {
      if(!walk_window<H>(end.market,w.trades,w.requests,w.positions,trades,w.walk,grid)&&!grid.rank())w.error=1;
      for(unsigned t=grid.rank();t<trades;t+=grid.size())outputs[w.trade_to_event[t]].result.trade=w.walk.outcomes[t];
      if(!grid.rank()) {
#if TC_MAKER_SLOTS
        walk_slots_after(auth::slot_market(end),w.walk.fills,w.walk.fill_count);
#endif
        // the run's requests after its last trade took their positions at admission
#ifndef TC_BREAK_WALK_SLOTS_EXECUTED
        end.market.executed=w.slots_executed;
#endif
        w.matched+=trades;++w.slots_runs;
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
        walk_diag_take(w);
#endif
      }
    }
    grid.sync();
    const uint32_t at=*reinterpret_cast<volatile uint32_t*>(&w.end);
    if(at>=count)break;
    if(!grid.rank()) {
      auto& out=outputs[at];FactVerification fact{facts[at]};auth::ScalarExecution execution;
#if TC_MAKER_SLOTS
      execution.kept=&end.kept;execution.bank_kept=&end.bank_kept;
#else
      execution.kept=&end.kept;
#endif
#if TC_SETTLEMENT
      if(settle::is_import(requests[at].bytes,requests[at].length))w.slots_imports=1;
#endif
      out.admission=auth::apply_with(end,genesis,requests[at].bytes,requests[at].length,out.result,scratch[0],fact,execution);
      for(unsigned k=0;k<32;++k)out.hash[k]=0;
      ++w.applications;w.begin=at+1;
    }
    grid.sync();
  }
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(3);
#endif
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  // P3: the same record pass in parallel (admit.cuh records)
  wadmit::records(&end,&parent,&genesis,outputs,count,&w.error,grid);
#else
  if(!grid.rank()) {
    // as the deferred path (execute_prefixes below): every applied event recorded again in
    // stream order with its real outcome; a retry answered from what it retries
    auth::restore_transcript(end,parent);
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[i];auto& result=out.result;
      if(out.admission==auth::RETRY) {
        auto kept=auth::receipt_at(end,result.position);
        if(kept)result=kept->result;
      }
      if(out.admission==auth::APPLIED&&!auth::record(end,genesis,result))w.error=1;
    }
  }
  grid.sync();
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(4);
#endif
  if(*reinterpret_cast<volatile uint32_t*>(&w.slots_imports)) {
    // an import resets both trees (settle/chain_auth.cuh); the scalar path's later events
    // then find them not following: the same here
    if(!grid.rank()) {
      merkle::kept_reset(end.kept);
#if TC_MAKER_SLOTS
      slots::bank_kept_reset(end.bank_kept);
#endif
    }
  } else {
    merkle::kept_derive(parent.market,parent.kept,end.market,end.kept,grid);
#if TC_MAKER_SLOTS
    if(!grid.rank()) {
      // the bank's tree: the parent's, every record the window changed marked
      end.bank_kept=parent.bank_kept;
      for(uint32_t slot=0;slot<slots::SLOT_BANK;++slot) {
        const uint8_t* a=reinterpret_cast<const uint8_t*>(&parent.bank.slots[slot]);
        const uint8_t* b=reinterpret_cast<const uint8_t*>(&end.bank.slots[slot]);
        for(uint32_t k=0;k<sizeof(slots::SlotRecord);++k)if(a[k]!=b[k]){slots::bank_kept_mark(end.bank_kept,slot);break;}
      }
      if(slots::bank_kept_follows(end.bank_kept,parent.market))slots::bank_kept_name(end.bank_kept,end.market);
      else slots::bank_kept_reset(end.bank_kept);
    }
#endif
  }
  grid.sync();
  if(!grid.rank()) {
    const bool bad=w.error||!auth::consistent(end)||end.receipt_count>H;++w.roots;
    for(unsigned i=0;i<count;++i)outputs[i].error=bad;
  }
  grid.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(5);
#endif
  return true;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H>
__device__ __noinline__ void execute_prefixes(const auth::State<R,S,H>& parent,
    const auth::Genesis<R>& genesis,const auth::Request* requests,uint32_t count,
#if TC_S5A_WINDOW
    PrefixOutput<R,S,H>* outputs,PrefixWork<R,S,H>& w,
    const VerificationFact* facts,auth::Scratch* scratch,GridGroup grid,auth::State<R,S,H>& end) {
#else
    PrefixOutput<R,S,H>* outputs,PrefixWork<R,S,H>& w,
    const VerificationFact* facts,auth::Scratch* scratch,GridGroup grid) {
#endif
  if(!grid.rank()) {
    w.begin=w.end=w.error=w.trade_count=0;w.applications=w.matched=w.singletons=0;
    w.roots=w.rebuilt_roots=w.root_cycles=0;
    w.resting_windows=w.resting_events=w.resting_levels=0;for(auto& n:w.resting_sm_mask)n=0;
    for(auto& n:w.segments)n=0;
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
    for(auto& x:w.diag_t)x=0;for(auto& x:w.diag_engine)x=0;w.diag_walk=w.diag_leaves=0;w.diag_t[0]=walk_diag_now();
#endif
  }
#if TC_MAKER_SLOTS || TC_SETTLEMENT
  // With slots on the collective matcher has no slot changes yet (it copies
  // no bank): every prefix is the scalar apply of the one before it, on whole
  // states, by one thread.
  // With settlement on as well: imports and the phase rule are in auth::apply_with,
  // which the collective matcher (and copy_authority, which has no phase) does not run.
  // The state is copied by the whole grid; its kept trees come with it and are
  // told what each event wrote, so each root hashes only what changed.
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS
  // M8: the walk (walk_slots_window above); false only for a capacity below ORDERS
  const bool walked=walk_slots_window(parent,genesis,requests,count,outputs,w,facts,scratch,grid,end);
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if(walked&&!grid.rank()){w.diag_t[2]=w.diag_t[1];walk_diag_line(w,count,2);}
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  if(walked&&!grid.rank())wadmit::par_line(w.admit,count);
#elif defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
  if(walked&&!grid.rank()){w.admit_diag={};wadmit::probe(&end,parent.receipt_count,&genesis,requests,0,count,facts,scratch,outputs,&w.admit_diag);
                           wadmit::probe_line<H>(&w.admit_diag,count,w.trade_count);}
#endif
#endif
  if(!walked) {
#endif
#if TC_S5A_WINDOW
  // S5a: one working state, copied from the parent once; every event applied to it in order.
  auth::copy_state(parent,end,grid);grid.sync();
  if(!grid.rank()) {
    bool bad=false;
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[i];FactVerification fact{facts[i]};auth::ScalarExecution execution;
#if TC_MAKER_SLOTS
      execution.kept=&end.kept;execution.bank_kept=&end.bank_kept;
#else
      execution.kept=&end.kept;
#endif
      out.admission=auth::apply_with(end,genesis,requests[i].bytes,requests[i].length,
        out.result,scratch[0],fact,execution);
      for(unsigned k=0;k<32;++k)out.hash[k]=0;
      ++w.applications;
    }
    bad=!auth::consistent(end)||end.receipt_count>H;++w.roots;
    for(unsigned i=0;i<count;++i)outputs[i].error=bad;
  }
  grid.sync();
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS
  }
#endif
#else
  for(unsigned i=0;i<count;++i) {
    auto& out=outputs[i];auth::copy_state(i?outputs[i-1].state:parent,out.state,grid);grid.sync();
    if(!grid.rank()) {
      FactVerification fact{facts[i]};auth::ScalarExecution execution;
#if TC_MAKER_SLOTS
      execution.kept=&out.state.kept;execution.bank_kept=&out.state.bank_kept;
#else
      execution.kept=&out.state.kept;
#endif
      out.admission=auth::apply_with(out.state,genesis,requests[i].bytes,requests[i].length,
        out.result,scratch[0],fact,execution);
      uint32_t rebuilt=0;uint64_t stamp=clock64();
#if TC_S5A
      // S5a: no root per order; the trees follow and are hashed once a node.
      (void)rebuilt;out.error=!auth::consistent(out.state)||out.state.receipt_count>H;for(unsigned k=0;k<32;++k)out.hash[k]=0;
#else
      out.error=!auth::commitment_kept(out.state,genesis,out.hash,&rebuilt);
#endif
      w.root_cycles+=clock64()-stamp;++w.applications;++w.roots;w.rebuilt_roots+=rebuilt;
    }
    grid.sync();
  }
#endif
  if(!grid.rank()) {
    // The runner's accounting of windows (one-event windows are singletons).
    w.singletons=count==1;w.matched=count==1&&outputs[0].admission==auth::APPLIED&&outputs[0].result.kind==auth::TRADE;
  }
  grid.sync();return;
#endif
  // One ready event needs no deferred market pass, prediction matrices or
  // repeated copies. Signature facts still bind the exact request and key;
  // the original ordered authority and matcher execute directly on the GPU.
#if TC_S5A_WINDOW
  // S5a: the one output's state is the window's end state.
  if(count==1) {
    auto& out=outputs[0];
    copy_market(parent.market,end.market,grid);copy_authority(parent,end,grid);
    merkle::kept_copy(parent.kept,end.kept,grid);grid.sync();
    if(!grid.rank()) {
      FactVerification fact{facts[0]};auth::ScalarExecution execution;execution.kept=&end.kept;
      out.admission=auth::apply_with(end,genesis,requests[0].bytes,requests[0].length,
        out.result,scratch[0],fact,execution);
      out.error=!auth::consistent(end)||end.receipt_count>H;for(unsigned k=0;k<32;++k)out.hash[k]=0;
      w.roots=1;w.applications=w.singletons=1;w.matched=out.admission==auth::APPLIED&&out.result.kind==auth::TRADE;
    }
    grid.sync();return;
  }
#else
  if(count==1) {
    auto& out=outputs[0];
    copy_market(parent.market,out.state.market,grid);copy_authority(parent,out.state,grid);
    merkle::kept_copy(parent.kept,out.state.kept,grid);grid.sync();
    if(!grid.rank()) {
      // The state's trees came with it from the parent; the matcher tells them
      // what this one event wrote, and only that is hashed again.
      FactVerification fact{facts[0]};auth::ScalarExecution execution;execution.kept=&out.state.kept;
      out.admission=auth::apply_with(out.state,genesis,requests[0].bytes,requests[0].length,
        out.result,scratch[0],fact,execution);
      uint32_t rebuilt=0;uint64_t stamp=clock64();
#if TC_S5A
      // S5a: no root per order; the trees follow and are hashed once a node.
      (void)rebuilt;out.error=!auth::consistent(out.state)||out.state.receipt_count>H;for(unsigned k=0;k<32;++k)out.hash[k]=0;
#else
      out.error=!auth::commitment_kept(out.state,genesis,out.hash,&rebuilt);
#endif
      w.root_cycles=clock64()-stamp;w.roots=1;w.rebuilt_roots=rebuilt;
      w.applications=w.singletons=1;w.matched=out.admission==auth::APPLIED&&out.result.kind==auth::TRADE;
    }
    grid.sync();return;
  }
#endif
#if defined(TC_END_GRID) && TC_END_GRID
  // P4.9: the same copies in 8-byte words over the whole grid (copy_authority gives each session's
  // ~3.9 KB table to one thread; the receipts are H entries).
  {
    static_assert(sizeof(w.authority.roots)%8==0&&sizeof(w.authority.sessions)%8==0&&sizeof(w.authority.receipts)%8==0,
                  "word copies");
    wadmit::copy_words(parent.roots,w.authority.roots,sizeof(parent.roots),grid);
    wadmit::copy_words(parent.sessions,w.authority.sessions,sizeof(parent.sessions),grid);
    wadmit::copy_words(parent.receipts,w.authority.receipts,sizeof(parent.receipts),grid);
    auth::copy_pending(parent,w.authority,grid);
    for(unsigned i=grid.rank();i<32;i+=grid.size())w.authority.history[i]=parent.history[i];
    if(!grid.rank()){w.authority.session_count=parent.session_count;w.authority.receipt_count=parent.receipt_count;
      w.authority.transcript=parent.transcript;}
  }
  copy_market(parent.market,w.market,grid);grid.sync();
#else
  copy_authority(parent,w.authority,grid);copy_market(parent.market,w.market,grid);grid.sync();
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(1);
#endif
  // The scan walks this book's lines: one check of it a window, by a thread
  // that has nothing else to do while the authority pass runs.
#if defined(TC_BOOK_PAR) && TC_BOOK_PAR
  // P4: with the authority pass in parallel no thread waits for it: the same check by the whole
  // grid (book_check.cuh), in the dead resting-lane scratch (S5a walk: `taken` is never used).
  {
#if defined(TC_BOOK_DIAG) && TC_BOOK_DIAG
    const unsigned long long t0_=walk_diag_now();
#endif
    static_assert(sizeof(book::Work)<=sizeof(w.taken),"the book check's scratch fits the resting lane's");
    book::check(&w.market,reinterpret_cast<book::Work*>(&w.taken[0][0]),&w.structure,grid);
#if defined(TC_BOOK_DIAG) && TC_BOOK_DIAG
    if(!grid.rank())w.diag_t[6]=walk_diag_now()-t0_;
#endif
  }
#elif defined(TC_BOOK_DIAG) && TC_BOOK_DIAG
  if(grid.rank()==1){const unsigned long long t0_=walk_diag_now();w.structure=valid_book_structure(w.market);w.diag_t[6]=walk_diag_now()-t0_;}
#else
  if(grid.rank()==1)w.structure=valid_book_structure(w.market);
#endif
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  // P3: the window's admission in parallel (admit.cuh): the same bytes as the loop below.
  if(!grid.rank()){w.authority.market.market=parent.market.market;w.authority.market.executed=parent.market.executed;wadmit::work_reset(w.admit);}
  grid.sync();
  wadmit::window<true>(&w.authority,&genesis,requests,0,count,outputs,&w,facts,scratch,grid);
  // S5a: the authority metadata once, as the window's last event left it: copied by the whole grid
  // in 8-byte words (the sessions carry their prepared tables, ~3.9 KB each).
  wadmit::copy_words(w.authority.roots,end.roots,sizeof(end.roots),grid);
  wadmit::copy_words(w.authority.sessions,end.sessions,sizeof(end.sessions),grid);
  auth::copy_pending(w.authority,end,grid);
  if(!grid.rank()){end.session_count=w.authority.session_count;end.receipt_count=w.authority.receipt_count;}
#else
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
  unsigned long long admit_cyc=0,admit_ns=0;
#endif
  if(!grid.rank()) {
    w.authority.market.market=parent.market.market;w.authority.market.executed=parent.market.executed;
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
    admit_cyc=clock64();admit_ns=wadmit::diag_now();
#endif
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[i];FactVerification fact{facts[i]};DeferredExecution<PrefixWork<R,S,H>> execution{w,i};
      out.admission=auth::apply_with(w.authority,genesis,requests[i].bytes,requests[i].length,
        out.result,scratch[0],fact,execution);
      ++w.applications;out.error=0;
#if TC_S5A_WINDOW
      w.event_positions[i]=w.authority.market.executed;w.event_trades[i]=w.trade_count;
    }
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
    w.admit_diag={};w.admit_diag.cyc=clock64()-admit_cyc;w.admit_diag.ns=wadmit::diag_now()-admit_ns;
#endif
    // S5a: the authority metadata once, as the window's last event left it.
    for(unsigned j=0;j<R;++j)end.roots[j]=w.authority.roots[j];
    for(unsigned j=0;j<S;++j)end.sessions[j]=w.authority.sessions[j];
    auth::copy_pending(w.authority,end);
    end.session_count=w.authority.session_count;end.receipt_count=w.authority.receipt_count;
  }
#else
      // Scalar owner copies only authority metadata; the much larger books
      // are materialized cooperatively after shared matching below.
      for(unsigned j=0;j<R;++j)out.state.roots[j]=w.authority.roots[j];
      for(unsigned j=0;j<S;++j)out.state.sessions[j]=w.authority.sessions[j];
      auth::copy_pending(w.authority,out.state);
      out.state.session_count=w.authority.session_count;out.state.receipt_count=w.authority.receipt_count;
      w.event_positions[i]=w.authority.market.executed;w.event_trades[i]=w.trade_count;
    }
  }
#endif
#endif
  grid.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(2);
#endif
#if TC_S5A_WALK
  // S5a: one walk over the window's trades on its one market, then their
  // leaves side by side (walk.cuh), in place of the scan, resting and
  // one-at-a-time passes below.
  if(!grid.rank()&&!w.structure)w.error=1;
  grid.sync();
  if(!w.error) {
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
    // P4.8: the book check's map of w.market (unchanged since: admission defers every trade) builds the
    // engine's index slot by slot (TC_INDEX_PAR=2: the hooks without the map, the measurement's baseline).
    {
      const book::Work* bw_=reinterpret_cast<const book::Work*>(&w.taken[0][0]);
      const bool map_=TC_INDEX_PAR==1;
      if(!walk_window<H>(w.market,w.trades,w.requests,w.positions,w.trade_count,w.walk,grid,
                         map_?bw_->jump[book::ROUNDS&1]:nullptr,map_?bw_->owner:nullptr)&&!grid.rank())w.error=1;
    }
#else
    if(!walk_window<H>(w.market,w.trades,w.requests,w.positions,w.trade_count,w.walk,grid)&&!grid.rank())w.error=1;
#endif
    for(unsigned t=grid.rank();t<w.trade_count;t+=grid.size())outputs[w.trade_to_event[t]].result.trade=w.walk.outcomes[t];
    if(!grid.rank()){w.matched+=w.trade_count;w.begin=w.end=w.trade_count;}
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
    if(!grid.rank())walk_diag_take(w);
#endif
  }
  grid.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(3);
#endif
#else
  if(!grid.rank()){if(!w.structure)w.error=1;through_survey(w.market,w.trades,w.trade_count,w.scan);w.scan.run.cut_short=0;}
  grid.sync();
#if TC_COLLATERAL
  through_bound(w.market,w.trades,w.trade_count,w.scan,grid);
#else
  through_bound(w.market,w.scan,grid);
#endif
  grid.sync();
  while(!w.error&&w.begin<w.trade_count) {
    // A stretch with no possible fill goes to the resting lane, level by level.
    // Anything else is a run through its cancels, or one event at a time.
    if(!grid.rank()) {
#if TC_COLLATERAL
      // Collateral: no resting lane (parallel/resting_prefix.cuh keeps no
      // resting sums and admits no order against collateral): runs and tc only.
      w.end=w.begin;w.resting=false;
#else
      w.end=resting_span(w.market,w.trades,w.begin,w.trade_count);
      w.resting=w.end>w.begin+1;
#endif
      // w.end is the planned end of the run from here on: the scan is held to it.
      if(!w.resting){through_plan(w.market,w.trades,w.begin,w.trade_count,w.scan);w.end=w.scan.run.end;}
    }
    grid.sync();
    if(w.resting) {
      if(!resting_prefixes(w,outputs,grid))break;
      if(!grid.rank()){w.matched+=w.end-w.begin;w.begin=w.end;}
      grid.sync();continue;
    }
    auto& run=w.scan.run;
    if(run.reason==SCAN)through_prefixes(w,outputs,grid);
    if(run.reason!=SCAN) {
      // Nothing the scan recorded is used. Each event executes exactly once on
      // the window's market, then the grid snapshots the state it left.
      for(unsigned i=run.begin;i<run.end;++i) {
        auto& out=outputs[w.trade_to_event[i]];
#if TC_FORMAT_B
        if(!grid.rank()){w.market.executed=w.positions[i]-1;apply_event(&w.market,&w.trades[i],&out.result.trade,nullptr,w.requests[i]);}
#else
        if(!grid.rank()){w.market.executed=w.positions[i]-1;apply_event(&w.market,&w.trades[i],&out.result.trade);}
#endif
#if TC_S5A_WINDOW
        (void)out;grid.sync(); // S5a: no market per output
#else
        grid.sync();copy_market(w.market,out.state.market,grid);grid.sync();
#endif
      }
    }
    grid.sync();
    if(!grid.rank()){++w.segments[run.reason];w.matched+=run.end-run.begin;w.begin=w.end=run.end;}
    grid.sync();
  }
#endif
  if(w.error) {
    for(unsigned i=grid.rank();i<count;i+=grid.size())outputs[i].error=1;
    grid.sync();return;
  }
  // Non-trade events retain the most recent book, but advance their own
  // authenticated position when admitted. All source trade snapshots are
  // immutable before this pass, including when several blocks share a source.
#if !TC_S5A_WINDOW
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    auto trades=w.event_trades[i];
    if(!trades||w.trade_to_event[trades-1]!=i) {
      const auto& source=trades?outputs[w.trade_to_event[trades-1]].state.market:parent.market;
      copy_market(source,outputs[i].state.market,BlockGroup{});
      __syncthreads();
      if(!threadIdx.x)outputs[i].state.market.executed=w.event_positions[i];
    }
    __syncthreads();
  }
  grid.sync();
#endif
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  // P3: the record pass in parallel (admit.cuh records), then the transcript once, as below.
  wadmit::records(&w.authority,&parent,&genesis,outputs,count,&w.error,grid);
  if(!grid.rank()){for(unsigned j=0;j<32;++j)end.history[j]=w.authority.history[j];end.transcript=w.authority.transcript;}
  grid.sync();
#else
  if(!grid.rank()) {
    // Admission recorded each trade before its outcome existed. Start again
    // from the parent's transcript and record every applied event in stream
    // order with its real outcome; each prefix keeps the transcript as of itself.
    auth::restore_transcript(w.authority,parent);
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[i];auto& result=out.result;
      if(out.admission==auth::RETRY) {
        // A retry of an earlier event of this window was answered before that
        // event's outcome existed; it has been recorded by now.
        auto kept=auth::receipt_at(w.authority,result.position);
        if(kept)result=kept->result;
      }
      if(out.admission==auth::APPLIED&&!auth::record(w.authority,genesis,result))w.error=1;
#if !TC_S5A_WINDOW
      for(unsigned j=0;j<32;++j)out.state.history[j]=w.authority.history[j];
      out.state.transcript=w.authority.transcript;
#endif
    }
#if TC_S5A_WINDOW
    // S5a: the transcript once, as of the window's last event.
    for(unsigned j=0;j<32;++j)end.history[j]=w.authority.history[j];
    end.transcript=w.authority.transcript;
#endif
  }
  grid.sync();
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(4);
#endif
  if(w.error) {
    for(unsigned i=grid.rank();i<count;i+=grid.size())outputs[i].error=1;
    grid.sync();return;
  }
#if TC_S5A_WINDOW
  // S5a: the window's end state, once: the market as the last event left it
  // (a non-trade event keeps the last trade's book at its own position), the
  // receipts this window reached, the parent's trees marked where it changed.
#if defined(TC_END_GRID) && TC_END_GRID
  // P4.9: the same end state built by the whole grid (it was block 0's alone: at H 16,384 the 16,384
  // receipts made it ~1.7 ms a window); the same writes, the receipts in 8-byte words.
  {
    copy_market(w.market,end.market,grid);
    const uint64_t base=parent.market.executed,upto=w.event_positions[count-1];
    constexpr uint32_t RW=sizeof(auth::Receipt)/8;
    static_assert(sizeof(auth::Receipt)%8==0&&alignof(auth::Receipt)>=8,"receipts in words");
    const uint64_t* fa=reinterpret_cast<const uint64_t*>(w.authority.receipts);
    const uint64_t* fp=reinterpret_cast<const uint64_t*>(parent.receipts);
    uint64_t* te=reinterpret_cast<uint64_t*>(end.receipts);
    for(uint64_t k=grid.rank();k<uint64_t(H)*RW;k+=grid.size()) {
      const uint32_t j=uint32_t(k/RW);
      const uint64_t q=base+1+((j+H-uint32_t(base%H))%H);
#ifdef TC_END_GRID_BREAK_RECEIPTS
      te[k]=q<upto?fa[k]:fp[k];  // Broken build (K6): the window's last position's receipt from the parent
#else
      te[k]=q<=upto?fa[k]:fp[k];
#endif
    }
    grid.sync();
    if(!grid.rank()) {
      const auto trades=w.event_trades[count-1];
      if(!trades||w.trade_to_event[trades-1]!=count-1)end.market.executed=upto;
    }
    grid.sync();
#if defined(TC_END_DIAG) && TC_END_DIAG
    const unsigned long long kd0_=walk_diag_now();
#endif
    merkle::kept_derive(parent.market,parent.kept,end.market,end.kept,grid);
#if defined(TC_END_DIAG) && TC_END_DIAG
    if(!grid.rank())w.diag_t[7]=walk_diag_now()-kd0_;
#endif
    if(!grid.rank()){w.error=!auth::consistent(end)||end.receipt_count>H;++w.roots;}
  }
  if(false) {
#else
  if(!blockIdx.x) {
#endif
    copy_market(w.market,end.market,BlockGroup{});
    const uint64_t base=parent.market.executed,upto=w.event_positions[count-1];
    for(unsigned j=threadIdx.x;j<H;j+=blockDim.x) {
      uint64_t q=base+1+((j+H-uint32_t(base%H))%H);
      end.receipts[j]=q<=upto?w.authority.receipts[j]:parent.receipts[j];
    }
    __syncthreads();
    if(!threadIdx.x) {
      const auto trades=w.event_trades[count-1];
      if(!trades||w.trade_to_event[trades-1]!=count-1)end.market.executed=upto;
    }
    __syncthreads();
    merkle::kept_derive(parent.market,parent.kept,end.market,end.kept,BlockGroup{});
    if(!threadIdx.x){w.error=!auth::consistent(end)||end.receipt_count>H;++w.roots;}
    __syncthreads();
  }
  grid.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  TC_WALK_DIAG_T(5);
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG && TC_S5A_WALK
  if(!grid.rank())walk_diag_line(w,count,1);
#if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR
  if(!grid.rank())wadmit::par_line(w.admit,count);
#elif defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
  if(!grid.rank()){wadmit::probe(&w.authority,parent.receipt_count,&genesis,requests,0,count,facts,scratch,outputs,&w.admit_diag);
                   wadmit::probe_line<H>(&w.admit_diag,count,w.trade_count);}
#endif
#if defined(TC_BOOK_DIAG) && TC_BOOK_DIAG
  // P4: the book-structure check's span (ns; rank 1's own with the sequential check, the grid's with TC_BOOK_PAR)
  if(!grid.rank())printf("TCB H=%u par=%u vbs=%llu\n",H,unsigned(TC_BOOK_PAR_ON),w.diag_t[6]);
#endif
#if defined(TC_END_DIAG) && TC_END_DIAG
  // P4.9: kept_derive's span inside the end stage (ns)
  if(!grid.rank())printf("TCE H=%u kd=%llu\n",H,w.diag_t[7]);
#endif
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
  // P4.8: the engine's index builds of this window (ns, global timer; TC_INDEX_PAR 1 by slots, 2 by levels)
  if(!grid.rank())printf("TCI H=%u mode=%u ib=%llu\n",H,unsigned(TC_INDEX_PAR),w.diag_engine[11]);
#endif
#endif
  for(unsigned i=grid.rank();i<count;i+=grid.size()){outputs[i].error=w.error;for(unsigned k=0;k<32;++k)outputs[i].hash[k]=0;}
  grid.sync();
#else
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    auto& out=outputs[i];
    // Future receipts are not part of this prefix. Inactive storage is copied
    // from the immutable parent, never from a later authority snapshot.
    // Slot j holds one position of this window, q; the prefix has it only if
    // the prefix reaches q. Otherwise the slot is still the parent's.
    const uint64_t base=parent.market.executed,upto=w.event_positions[i];
    for(unsigned j=threadIdx.x;j<H;j+=blockDim.x) {
      uint64_t q=base+1+((j+H-uint32_t(base%H))%H);
      out.state.receipts[j]=q<=upto?w.authority.receipts[j]:parent.receipts[j];
    }
    __syncthreads();
    // This prefix's trees: the parent's, with every leaf the prefix changed
    // marked by comparing the two states. The lanes that built the prefix are
    // not asked what they wrote. Then only the marked leaves are hashed.
    merkle::kept_derive(parent.market,parent.kept,out.state.market,out.state.kept,BlockGroup{});
    uint32_t rebuilt=0;uint64_t stamp=clock64();
#if TC_S5A
    if(!threadIdx.x){(void)rebuilt;out.error=!auth::consistent(out.state)||out.state.receipt_count>H;for(unsigned k=0;k<32;++k)out.hash[k]=0;}
#else
    if(!threadIdx.x)out.error=!auth::commitment_kept(out.state,genesis,out.hash,&rebuilt);
#endif
    if(!threadIdx.x){atomicAdd(&w.root_cycles,(unsigned long long)(clock64()-stamp));atomicAdd(&w.roots,1ull);atomicAdd(&w.rebuilt_roots,(unsigned long long)rebuilt);}
    __syncthreads();
  }
  grid.sync();
#endif
}
#endif  // !TC_UNIFIED
} // namespace tc::parallel
