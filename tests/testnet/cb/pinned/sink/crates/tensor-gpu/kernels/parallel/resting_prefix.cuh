#pragma once
#include "market.cuh"

namespace tc::parallel {
#if !TC_UNIFIED
// A conservative span with no possible fill. Earlier cancellations never relax
// these bounds: that can shorten a span, but cannot move a later fill ahead of
// them. Both initial liquidity and every earlier addition participate in the
// bounds, including liquidity introduced at the same price as a later taker.
TC_FN unsigned resting_span(const MarketState& initial,const TxVector* events,
                            unsigned begin,unsigned count) {
  unsigned bid=initial.best_bid,ask=initial.best_ask,additions=0,end=begin;
  for(;end<count;++end) {
    const auto& tx=events[end];
    if(validate(&initial,&tx)!=OK||tx.op!=OP_LIMIT)continue;
    if(tx.side==BID ? ask!=NIL&&tx.price>=ask : bid!=NIL&&tx.price<=bid)break;
    // Reserve only slots that were free before the span. Reuse following an
    // earlier cancellation is handled by the next span/original GPU matcher.
    // This is an execution proof, not a new book-capacity rejection rule.
    if(additions==ORDERS-initial.live)break;
    ++additions;
    if(tx.side==BID){if(bid==NIL||tx.price>bid)bid=tx.price;}
    else if(ask==NIL||tx.price<ask)ask=tx.price;
  }
  return end;
}

// Work/Output are the shared tentative-prefix scratch and output types. One
// GPU worker owns a price level for the whole span, executes its events once in
// canonical order, and captures that level in every intermediate state. Levels
// share no live/reserved slots and have no balance effects in this span.
template<typename Work,typename Output>
__device__ __noinline__ bool resting_prefixes(Work& w,Output* outputs,GridGroup grid) {
  const unsigned count=w.end-w.begin;
  const auto* events=w.trades+w.begin;
  const auto& initial=w.market;
  auto& local=w.scan;
  if(!grid.rank()) {
    uint64_t previous=initial.executed;
    if(!valid_book_structure(initial))w.error=1;
    for(unsigned i=0;i<count;++i) {
      if(w.positions[w.begin+i]<=previous)w.error=1;
      previous=w.positions[w.begin+i];
    }
  }
  grid.sync();if(w.error)return false;
  copy_market(initial,local.candidate,grid);
#if TC_S5A_WINDOW
  // S5a: only the span's last market is built (w.spare; taken row 0), not one per event.
  for(unsigned k=grid.rank();k<ORDERS;k+=grid.size())w.taken[0][k]=0;
  for(unsigned slot=grid.rank();slot<ORDERS;slot+=grid.size())local.alive[slot]=0;
  copy_market(initial,w.spare,grid);
#else
  for(unsigned k=grid.rank();k<count*ORDERS;k+=grid.size())w.taken[k/ORDERS][k%ORDERS]=0;
  for(unsigned slot=grid.rank();slot<ORDERS;slot+=grid.size())local.alive[slot]=0;
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    copy_market(initial,outputs[w.trade_to_event[w.begin+i]].state.market,BlockGroup{});
    __syncthreads();
  }
#endif
  if(!grid.rank()) {
    auto slot=initial.free_head;
    for(unsigned i=0;i<count;++i) {
      auto reason=validate(&initial,&events[i]);local.valid[i]=reason==OK;local.slots[i]=NIL;
      auto& result=outputs[w.trade_to_event[w.begin+i]].result.trade;
      blank_outcome(result,w.positions[w.begin+i]);
      if(reason!=OK){result.status=STATUS_REJECTED;result.reason=reason;}
      else if(events[i].op==OP_LIMIT){local.slots[i]=slot;slot=initial.orders[slot].next;}
    }
  }
  grid.sync(); // resting prefix initialization fence
  for(unsigned level=grid.task_rank();level<2*TICKS;level+=grid.size()) {
    const unsigned side=level/TICKS,price=level%TICKS;
    auto& candidate=local.candidate;
    bool touched=false;
    for(auto slot=initial.levels[side][price].head;slot!=NIL;slot=initial.orders[slot].next)local.alive[slot]=1;
    for(unsigned i=0;i<count;++i) {
      const auto& tx=events[i];
      if(local.valid[i]&&tx.side==side&&tx.price==price) {
        local_event(candidate,tx,w.positions[w.begin+i],local.slots[i],local.alive,
                    outputs[w.trade_to_event[w.begin+i]].result.trade);
        touched=true;
      }
#if !TC_S5A_WINDOW
      auto& m=outputs[w.trade_to_event[w.begin+i]].state.market;
      m.levels[side][price]=candidate.levels[side][price];
      for(auto slot=candidate.levels[side][price].head;slot!=NIL;slot=candidate.orders[slot].next) {
        m.orders[slot]=candidate.orders[slot];w.taken[i][slot]=1;
      }
#endif
    }
#if TC_S5A_WINDOW
    // The level as the span's last event left it.
    auto& m=w.spare;
    m.levels[side][price]=candidate.levels[side][price];
    for(auto slot=candidate.levels[side][price].head;slot!=NIL;slot=candidate.orders[slot].next) {
      m.orders[slot]=candidate.orders[slot];w.taken[0][slot]=1;
    }
#endif
    if(touched) {
      atomicAdd(&w.resting_levels,1ull);
      auto sm=sm_id();if(sm<512)atomicOr(w.resting_sm_mask+sm/64,1ull<<(sm%64));
    }
  }
  grid.sync(); // every level snapshot is immutable before allocator reconciliation
#if TC_S5A_WINDOW
  if(!grid.rank()) {
    auto& m=w.spare;
    m.live=0;m.free_head=NIL;
    for(unsigned slot=ORDERS;slot-->0;) {
      if(w.taken[0][slot])++m.live;
      else {m.orders[slot].next=m.free_head;m.free_head=slot;}
    }
    m.best_bid=m.best_ask=NIL;
    for(unsigned price=0;price<TICKS;++price) {
      if(m.levels[BID][price].head!=NIL)m.best_bid=price;
      if(m.best_ask==NIL&&m.levels[ASK][price].head!=NIL)m.best_ask=price;
    }
    m.executed=w.positions[w.end-1];
  }
#else
  for(unsigned i=blockIdx.x;i<count;i+=gridDim.x) {
    auto& m=outputs[w.trade_to_event[w.begin+i]].state.market;
    if(!threadIdx.x) {
      m.live=0;m.free_head=NIL;
      for(unsigned slot=ORDERS;slot-->0;) {
        if(w.taken[i][slot])++m.live;
        else {m.orders[slot].next=m.free_head;m.free_head=slot;}
      }
      m.best_bid=m.best_ask=NIL;
      for(unsigned price=0;price<TICKS;++price) {
        if(m.levels[BID][price].head!=NIL)m.best_bid=price;
        if(m.best_ask==NIL&&m.levels[ASK][price].head!=NIL)m.best_ask=price;
      }
      m.executed=w.positions[w.begin+i];
    }
    __syncthreads();
  }
#endif
  grid.sync();
  if(!grid.rank()) {
#if TC_FORMAT_B
    // Format B: each event's leaf (no fills on this lane); the prefix's market
    // keeps the window's version tag (copied with the market above).
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[w.trade_to_event[w.begin+i]];auto& result=out.result.trade;Sha256 hash;
      leaf_begin(&hash,w.requests[w.begin+i]);
      sha_update(&hash,&result,32);sha_final(&hash,result.digest);
    }
#else
    uint8_t digest[32];for(unsigned j=0;j<32;++j)digest[j]=initial.digest[j];
    for(unsigned i=0;i<count;++i) {
      auto& out=outputs[w.trade_to_event[w.begin+i]];auto& result=out.result.trade;Sha256 hash;
      sha_init(&hash);sha_update(&hash,digest,32);sha_update(&hash,&events[i],64);
      sha_update(&hash,&result,32);sha_final(&hash,result.digest);
      for(unsigned j=0;j<32;++j)out.state.market.digest[j]=digest[j]=result.digest[j];
    }
#endif
    ++w.resting_windows;w.resting_events+=count;
  }
  grid.sync();
#if TC_S5A_WINDOW
  copy_market(w.spare,w.market,grid);
#else
  copy_market(outputs[w.trade_to_event[w.end-1]].state.market,w.market,grid);
#endif
  grid.sync();return true;
}
#endif  // !TC_UNIFIED
} // namespace tc::parallel
