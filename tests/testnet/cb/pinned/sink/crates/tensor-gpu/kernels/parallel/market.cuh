#pragma once
#include "../state_commitment.cuh"
#include "group.cuh"

namespace tc::parallel {
// Computation scratch, not retained history or a new genesis allocation.
enum Fallback : uint32_t { OPTIMIZED, ONE_EVENT, INITIAL_CAPACITY, NO_LOCAL_WORK };
struct MarketMetrics {
  uint64_t cycles[8]; // lane 0 clock64 intervals on this one block/SM
  uint64_t local, contested, possible_crossers, actual_crossers, fills;
  uint32_t fallback, error;
};
#if !TC_UNIFIED
// (TC_UNIFIED: a market's parallel window over MarketState; the unified engine runs its sections on the scalar walk
// until slice U3 ports the lanes.)
// Collective typed copy: each array element has one writer, with no integer
// pointer aliasing of the enclosing state. Caller supplies the following barrier.
template<typename Group=BlockGroup>
TC_FN void copy_market(const MarketState& from,MarketState& to,Group group={}) {
  if(!group.rank()){to.executed=from.executed;to.market=from.market;to.free_head=from.free_head;
    to.live=from.live;to.best_bid=from.best_bid;to.best_ask=from.best_ask;to.pad=from.pad;}
  for(unsigned i=group.rank();i<32;i+=group.size())to.digest[i]=from.digest[i];
  for(unsigned i=group.rank();i<2*TICKS;i+=group.size())to.levels[i/TICKS][i%TICKS]=from.levels[i/TICKS][i%TICKS];
  for(unsigned i=group.rank();i<ORDERS;i+=group.size()){to.orders[i]=from.orders[i];group.worked();}
#if TC_RANGES
  for(unsigned i=group.rank();i<TICKS;i+=group.size())to.pool_slope[i]=from.pool_slope[i];
  for(unsigned i=group.rank();i<ORDERS;i+=group.size())to.order_range[i]=from.order_range[i];
#endif
  for(unsigned i=group.rank();i<ACCOUNTS;i+=group.size()){to.accounts[i]=from.accounts[i];
#if TC_RANGES
    for (unsigned j=0;j<8;++j) to.claims[i][j]=from.claims[i][j];
    to.prem[i]=from.prem[i];
#endif
#if TC_HAS_BALANCE_PREFLIGHT
    to.preflight.projected[i]=from.preflight.projected[i];to.preflight.touched[i]=from.preflight.touched[i];
    to.preflight.marked[i]=from.preflight.marked[i];
#endif
#if TC_COLLATERAL
    to.agg[i]=from.agg[i];}
#if TC_SPOT
  if(!group.rank()){to.total_base=from.total_base;to.total_quote=from.total_quote;to.grid_lo=from.grid_lo;
    to.grid_step=from.grid_step;to.grid_lot=from.grid_lot;to.test_faucet=from.test_faucet;to.co_pad=from.co_pad;
    for(int i=0;i<2;++i){to.roll_lots[i]=from.roll_lots[i];to.roll_ticks[i]=from.roll_ticks[i];}}
#else
#if TC_RANGES
  if (!group.rank()) {
    to.rterms = from.rterms; to.pool_wg_net = from.pool_wg_net;
    to.pool_pay_at_0 = from.pool_pay_at_0; to.pool_e_bound = from.pool_e_bound;
    to.ranged = from.ranged; to.ranged_resting = from.ranged_resting;
  }
#endif
#if TC_RELIST
  if(!group.rank()){to.k=from.k;to.k_pad=0;}
#endif
  if(!group.rank()){to.total_collateral=from.total_collateral;to.test_faucet=from.test_faucet;to.co_pad=from.co_pad;}
#endif
#if TC_CREDIT
  if(!group.rank()){to.credit_owner=from.credit_owner;to.credit_pad=from.credit_pad;to.credit_limit=from.credit_limit;
    to.short_d=from.short_d;to.short_r=from.short_r;}
#endif
#if TC_MARKET_TRANSFER
  if(!group.rank()){to.xpage=from.xpage; to.last_out=from.last_out; __builtin_memcpy(to.xh,from.xh,32);}
#endif
#if TC_ORACLE_CASH
  if(!group.rank()){to.oracle_in=from.oracle_in;to.oracle_out=from.oracle_out;}
#endif
#else
    }
#endif
}
template<uint32_t Tile> struct MarketWork {
  MarketState candidate;
  Outcome outcomes[Tile];
  uint32_t valid[Tile], contested[Tile], crosses[Tile], slots[Tile];
  uint32_t marked[2*TICKS], alive[ORDERS];
  uint32_t ask, bid, additions;
  MarketMetrics metrics;
};

TC_FN void blank_outcome(Outcome& o,uint64_t position) {
  o={}; o.position=position; o.status=STATUS_ACCEPTED;
}
// Only the owner of this level may edit its links/orders. Shared allocator,
// best-level caches, balances, digest and cursor are untouched here.
TC_FN void local_unlink(MarketState& m,uint32_t side,uint32_t price,uint32_t slot,uint32_t* alive) {
  auto& level=m.levels[side][price]; auto& order=m.orders[slot];
  if (order.prev!=NIL) m.orders[order.prev].next=order.next; else level.head=order.next;
  if (order.next!=NIL) m.orders[order.next].prev=order.prev; else level.tail=order.prev;
  alive[slot]=0;
}
TC_FN void local_event(MarketState& m,const TxVector& tx,uint64_t position,uint32_t reserved,
                       uint32_t* alive,Outcome& out) {
  blank_outcome(out,position);
  auto& level=m.levels[tx.side][tx.price];
  if (tx.op==OP_LIMIT) {
    auto& order=m.orders[reserved];
    order={position,tx.account,tx.qty,NIL,level.tail};
    if (level.tail!=NIL) m.orders[level.tail].next=reserved; else level.head=reserved;
    level.tail=reserved; alive[reserved]=1; out.rested=tx.qty;
  } else {
    auto slot=level.head;
    while (slot!=NIL && m.orders[slot].position!=tx.target) slot=m.orders[slot].next;
    if (slot==NIL) { out.status=STATUS_REJECTED; out.reason=NOT_FOUND; }
    else if (m.orders[slot].account!=tx.account) { out.status=STATUS_REJECTED; out.reason=NOT_OWNER; }
    else { out.rested=m.orders[slot].remaining; local_unlink(m,tx.side,tx.price,slot,alive); }
  }
}
// All threads in the supplied group must enter. Inputs are immutable GPU-resident work;
// positions are strictly increasing, include any gaps for authority controls,
// and are never derived from worker completion. No published input is modified.
template<uint32_t Tile,typename Group=BlockGroup>
#if TC_FORMAT_B
__device__ __noinline__ bool market_window(const MarketState& initial,const TxVector* events,
    const uint8_t (*requests)[32],const uint64_t* positions,uint32_t count,uint64_t final_position,MarketWork<Tile>& work,
#else
__device__ __noinline__ bool market_window(const MarketState& initial,const TxVector* events,
    const uint64_t* positions,uint32_t count,uint64_t final_position,MarketWork<Tile>& work,
#endif
    uint32_t worker_rotation=0,bool force_scalar=false,Group group={}) {
  auto lane=group.rank();
  uint64_t stamp=0;
  if (!lane) {
    stamp=clock64(); work.metrics={}; work.additions=0; work.ask=TICKS; work.bid=NIL;
    if (count>Tile || final_position<initial.executed) work.metrics.error=1;
    else {
      uint64_t previous=initial.executed;
      for (uint32_t i=0;i<count;++i) {
        if (positions[i]<=previous || positions[i]>final_position) work.metrics.error=1;
        previous=positions[i];
      }
      if (!valid_book_structure(initial)) work.metrics.error=2;
    }
  }
  group.sync();
  if (work.metrics.error) return false; // group-uniform
  copy_market(initial,work.candidate,group);
  for (uint32_t i=lane;i<2*TICKS;i+=group.size()) work.marked[i]=0;
  for (uint32_t i=lane;i<ORDERS;i+=group.size()) work.alive[i]=0;
  group.sync();
  if (!lane) { work.metrics.cycles[0]=clock64()-stamp; stamp=clock64(); }
  for (uint32_t i=group.task_rank();i<count;i+=group.size()) {
    const auto& tx=events[i]; work.valid[i]=validate(&initial,&tx)==OK;
    work.slots[i]=NIL; work.crosses[i]=work.contested[i]=0;
    if (work.valid[i] && tx.op==OP_LIMIT) {
      atomicAdd(&work.additions,1u);
      if (tx.side==ASK) atomicMin(&work.ask,tx.price);
      // NIL represents -infinity; encode bid extrema as price+1 for atomicMax.
    }
  }
  if (!lane) work.bid=initial.best_bid==NIL ? 0 : initial.best_bid+1;
  group.sync();
  for (uint32_t i=group.task_rank();i<count;i+=group.size())
    if (work.valid[i] && events[i].op==OP_LIMIT && events[i].side==BID) atomicMax(&work.bid,events[i].price+1);
  group.sync();
  for (uint32_t i=group.task_rank();i<count;i+=group.size()) {
    const auto& tx=events[i];
    if (!work.valid[i] || tx.op!=OP_LIMIT) continue;
    auto ask=initial.best_ask==NIL ? work.ask : min(work.ask,initial.best_ask);
    bool crosses=tx.side==BID ? ask<=tx.price : work.bid>tx.price;
    work.crosses[i]=crosses;
    if (!crosses) continue;
    atomicExch(&work.marked[tx.side*TICKS+tx.price],1u);
    if (tx.side==BID) for (uint32_t p=0;p<=tx.price;++p) atomicExch(&work.marked[ASK*TICKS+p],1u);
    else for (uint32_t p=tx.price;p<TICKS;++p) atomicExch(&work.marked[BID*TICKS+p],1u);
  }
  group.sync();
  for (uint32_t i=group.task_rank();i<count;i+=group.size()) {
    const auto& tx=events[i];
    if (work.valid[i]) work.contested[i]=work.marked[tx.side*TICKS+tx.price];
  }
  group.sync();
  if (!lane) {
    work.metrics.cycles[1]=clock64()-stamp; stamp=clock64();
    for (uint32_t i=0;i<count;++i) {
      work.metrics.possible_crossers+=work.crosses[i];
      if (work.valid[i]) {
        if (work.contested[i]) ++work.metrics.contested; else ++work.metrics.local;
      }
    }
    if (count<=1 || force_scalar) work.metrics.fallback=ONE_EVENT;
    else if (ORDERS-initial.live<work.additions) work.metrics.fallback=INITIAL_CAPACITY;
    else if (!work.metrics.local) work.metrics.fallback=NO_LOCAL_WORK;
    if (!work.metrics.fallback) {
      auto slot=initial.free_head;
      for (uint32_t i=0;i<count;++i) if (work.valid[i] && events[i].op==OP_LIMIT) {
        work.slots[i]=slot; slot=initial.orders[slot].next;
      }
    }
    work.metrics.cycles[2]=clock64()-stamp; stamp=clock64();
  }
  group.sync();
  if (!work.metrics.fallback) {
    // The validated initial live partition assigns every slot to one level.
    for (uint32_t level=lane;level<2*TICKS;level+=group.size())
      for (auto slot=initial.levels[level/TICKS][level%TICKS].head;slot!=NIL;slot=initial.orders[slot].next)
        work.alive[slot]=1;
    group.sync();
    // First occurrence owns the whole level. Input layout is canonical order;
    // no narrow price/position sort key or scheduling ticket is involved.
    for (uint32_t rank=group.task_rank();rank<count;rank+=group.size()) {
      auto i=(rank+worker_rotation)%count;
      if (!work.valid[i] || work.contested[i]) continue;
      const auto& tx=events[i]; bool first=true;
      for (uint32_t j=0;j<i;++j)
        if (work.valid[j] && !work.contested[j] && events[j].side==tx.side && events[j].price==tx.price) first=false;
      if (!first) continue;
      for (uint32_t j=i;j<count;++j)
        if (work.valid[j] && !work.contested[j] && events[j].side==tx.side && events[j].price==tx.price)
          local_event(work.candidate,events[j],positions[j],work.slots[j],work.alive,work.outcomes[j]);
    }
  }
  group.sync();
  if (!lane) {
    work.metrics.cycles[3]=clock64()-stamp; stamp=clock64();
    auto& m=work.candidate;
    if (!work.metrics.fallback) {
      // Quiescent reconciliation BEFORE contested matching. Retired and unused
      // reserved slots return exactly once; no concurrent free-list operations.
      m.live=0; m.free_head=NIL;
      for (uint32_t i=ORDERS;i-->0;) {
        if (work.alive[i]) ++m.live;
        else { m.orders[i].next=m.free_head; m.free_head=i; }
      }
      m.best_bid=m.best_ask=NIL;
      for (uint32_t p=0;p<TICKS;++p) {
        if (m.levels[BID][p].head!=NIL) m.best_bid=p;
        if (m.best_ask==NIL && m.levels[ASK][p].head!=NIL) m.best_ask=p;
      }
    }
    work.metrics.cycles[4]=clock64()-stamp;
    // Canonical streaming transcript pass. Contested events use the unchanged
    // scalar matcher/preflight and hash fills as they occur: no variable fill
    // scratch, truncation, or alternate transcript format in this baseline.
    for (uint32_t i=0;i<count;++i) {
      stamp=clock64();
      const auto& tx=events[i]; auto& o=work.outcomes[i];
      if (work.metrics.fallback) {
        m.executed=positions[i]-1;
#if TC_FORMAT_B
        apply_event(&m,&tx,&o,nullptr,requests?requests[i]:nullptr); // Original GPU fallback, with its leaf.
#else
        apply_event(&m,&tx,&o); // Original GPU fallback, including its transcript.
#endif
        work.metrics.cycles[5]+=clock64()-stamp;
        work.metrics.fills+=o.fills; work.metrics.actual_crossers+=o.fills!=0;
        continue;
      }
#if TC_FORMAT_B
      Sha256 hash; leaf_begin(&hash,requests?requests[i]:nullptr);
#else
      Sha256 hash; sha_init(&hash); sha_update(&hash,m.digest,32); sha_update(&hash,&tx,64);
#endif
      work.metrics.cycles[6]+=clock64()-stamp; stamp=clock64();
      m.executed=positions[i];
      if (!work.valid[i] || work.contested[i]) {
        blank_outcome(o,positions[i]); auto reason=validate(&m,&tx);
        if (reason==OK) reason=tx.op==OP_LIMIT ? do_limit(&m,&tx,&o,&hash) : do_cancel(&m,&tx,&o);
        if (reason!=OK) { o.status=STATUS_REJECTED; o.reason=reason; }
      }
      work.metrics.cycles[5]+=clock64()-stamp; stamp=clock64();
#if TC_FORMAT_B
      sha_update(&hash,&o,32); sha_final(&hash,o.digest);
#else
      sha_update(&hash,&o,32); sha_final(&hash,o.digest);
      for (unsigned j=0;j<32;++j) m.digest[j]=o.digest[j];
#endif
      work.metrics.cycles[6]+=clock64()-stamp;
      work.metrics.fills+=o.fills; work.metrics.actual_crossers+=o.fills!=0;
    }
    m.executed=final_position; stamp=clock64();
    if (!valid_book_structure(m)) work.metrics.error=3;
    work.metrics.cycles[7]=clock64()-stamp;
  }
  group.sync();
  return !work.metrics.error;
}
#endif  // !TC_UNIFIED
} // namespace tc::parallel
