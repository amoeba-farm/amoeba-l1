#pragma once
// S5a sub-slice 3 (TC_S5A_WALK, tc.cuh):
// the batched step's market walk. One thread applies a window's trades to ONE
// market in stream order with tc's own rules (validate, preflight_limit, the
// do_limit loop, do_cancel), writing each fill to a buffer instead of hashing
// it; then every event's format-B leaf is hashed from its request, its fills
// and its outcome head, one thread an event. Byte for byte tc::apply_event's
// market and outcome, event after event (tests/batched_node.cu lean_limit and
// bn_leaves_fmt of the batched-node work, with the chain's leaf domain
// and signed request hash). Included only under TC_S5A_WALK.
#include "../tc.cuh"
#include "group.cuh"
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS && TC_MAKER_SLOTS
// M8: the walk on a slots build. The walk
// and every engine lane apply tc's rules; slots::apply_slot_trade differs from them in four
// places, kept exact as follows:
//   1. a cancel naming a slot quote (target bit 63) is refused before any search
//      (SLOT_QUOTE): walk_slot_reason, in the walk's validation and in the engine's
//      validation pass (engine/window.cuh), so every lane sees it as a rejection;
//   2. bank.last_fill = the price of every fill: after the window, the price of its last
//      fill (walk_slots_after; nothing in a trade reads the bank);
//   3. a slot quote filled to zero leaves its slot's record: after the window, for every
//      slot quote that was a maker in the window and is no longer in the book
//      (walk_slots_after; only a fill removes a slot quote inside a run of trades);
//   4. a remainder rests only while live < capacity: the capacity is ORDERS (auth.cuh's
//      genesis is its one writer), so this is tc's "a free entry exists"; a state with a
//      smaller capacity takes the scalar path (prefix.cuh walk_slots_window).
#include "../../slots/bank.cuh"
namespace tc::parallel {
TC_FN uint8_t walk_slot_reason(const TxVector* tx, uint8_t reason) {
#if TC_COLLATERAL
  if (tx->op == OP_DEPOSIT || tx->op == OP_WITHDRAW) return reason;
#if TC_MARKET_TRANSFER
  if (tx->op == OP_TRANSFER_OUT || tx->op == OP_TRANSFER_IN) return UNKNOWN_OP; // scalar barriers
#endif
#if TC_ORACLE_CASH
  if (tx->op == OP_ORACLE_IN) return reason;
#endif
#endif
#ifdef TC_BREAK_WALK_SLOTS_CANCEL
  return reason;  // broken build (M8 prediction W3): a cancel of a slot quote searches the book
#else
  return reason == OK && tx->op != OP_LIMIT && (tx->target & slots::SLOT_BIT) ? uint8_t(slots::SLOT_QUOTE) : reason;
#endif
}
} // namespace tc::parallel
#endif
#if defined(TC_ENGINE) && TC_ENGINE
// The engine in place of the window's walk: the
// same outcomes, fills and market, by engine/window.cuh's lanes. Off by default.
#include "../engine/window.cuh"
#endif

namespace tc::parallel {
// Fills of one window: a fill either empties a resting order or ends its taker,
// so a window of `count` trades writes at most ORDERS + count of them.
template<uint32_t Tile> struct WalkWork {
#if TC_UNIFIED
  // The unified engine: a window's trades may empty every live section's book (uni::WINDOW_FILL_BOOKS; contract 19).
  FillRecord fills[uni::WINDOW_FILL_BOOKS*ORDERS+Tile];
#else
  FillRecord fills[ORDERS+Tile];
#endif
  Outcome outcomes[Tile];
  uint32_t fill_start[Tile],fill_count,error;
#if TC_CB_INERT_FULL_MARKET && TC_COLLATERAL && !TC_MAKER_SLOTS && TC_ENGINE
  uint32_t inert_flags;
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  // Diagnostics only (never read by a rule): this window's walk (or engine) and leaves, ns.
  unsigned long long diag_walk,diag_leaves;
#endif
#if defined(TC_ENGINE) && TC_ENGINE
  engine::Work<Tile> engine;  // the engine's scratch (16-byte aligned; not state)
#endif
};
#if !TC_UNIFIED
// tc::do_limit with each fill written to fills[k++] instead of hashed; the
// book and balance writes are tc's, in tc's order.
static __device__ __noinline__ uint8_t walk_limit(MarketState* m,const TxVector* tx,Outcome* o,FillRecord* fills,uint32_t& k) {
#if TC_RANGES
  const uint8_t reason = do_limit(m, tx, o, nullptr, nullptr, fills + k);
  k += o->fills;
  return reason;
#else
#if TC_COLLATERAL
  // Collateral (tc::do_limit; docs/markets.md): the
  // order is admitted against its owner's free collateral first, so a refused one writes no fill.
#ifndef TC_BREAK_CO_WALK_UNCHECKED
  {
    uint8_t admitted=co_admits(m,tx,ORDERS);
    if(admitted!=OK)return admitted;
  }
#endif  // broken build TC_BREAK_CO_WALK_UNCHECKED: the walk admits every order (record 10.2 P3)
#else
  if(!preflight_limit(m,tx))return ARITHMETIC_OVERFLOW;
#endif
  uint32_t side=tx->side,opp=side^1,remaining=tx->qty;
  Balance* taker=&m->accounts[tx->account];
  while(remaining>0) {
    uint32_t best=opp==ASK?m->best_ask:m->best_bid;
    if(best==NIL)break;
    if(side==BID?best>tx->price:best<tx->price)break;
    uint32_t slot=m->levels[opp][best].head;
#if defined(TC_BREAK_S5A_WALK_PRIORITY)
    // Broken build: a level's second order is taken before its first.
    if(m->orders[slot].next!=NIL)slot=m->orders[slot].next;
#endif
    Order* maker_order=&m->orders[slot];
    uint32_t take=remaining<maker_order->remaining?remaining:maker_order->remaining;
    FillRecord* f=&fills[k++];
    f->maker_position=maker_order->position;
    f->maker_account=maker_order->account;
    f->price=best;
    f->qty=take;
    f->pad=0;
    int64_t lots=side==BID?(int64_t)take:-(int64_t)take;
#if TC_SPOT
    // The spot market (tc::do_limit's spot form): LOT base a lot to the buyer, the maker's cost a lot back.
    int64_t base=(int64_t)((__int128)lots*m->grid_lot);
    int64_t cash=(int64_t)spot_cost(m,lots,best);
    co_agg_add(m->agg[maker_order->account],opp,-(int64_t)take,best);
#elif TC_COLLATERAL
    // k * q * p of collateral from buyer to seller; the maker's resting lots leave its sums.
    int64_t cash=lots*(int64_t)best*market_k(*m);
#ifndef TC_BREAK_CO_FILL_KEEPS_RESERVE
    co_agg_add(m->agg[maker_order->account],opp,-(int64_t)take,best);
#endif
#else
    int64_t cash=lots*(int64_t)best;
#endif
    Balance* maker=&m->accounts[maker_order->account];
    if(maker!=taker) {
#if TC_SPOT
      taker->base+=base; taker->quote-=cash; maker->base-=base; maker->quote+=cash;
      spot_roll_add(m,take,best);   // the term's roll input: fills between two accounts (tc::do_limit)
#elif TC_COLLATERAL
      taker->net_lots+=lots;
      taker->collateral-=cash;
      maker->net_lots-=lots;
      maker->collateral+=cash;
#else
      taker->net_lots+=lots;
      taker->cash_ticks-=cash;
      maker->net_lots-=lots;
      maker->cash_ticks+=cash;
#endif
    }
    maker_order->remaining-=take;
    remaining-=take;
    o->fills++;
    o->filled+=take;
    o->notional+=(uint64_t)take*best;
    if(maker_order->remaining==0)unlink_order(m,opp,best,slot);
  }
  if(remaining==0)return OK;
  if(m->free_head==NIL) {
    o->reason=REMAINDER_DROPPED;
    return OK;
  }
  uint32_t slot=m->free_head;
  Order* order=&m->orders[slot];
  m->free_head=order->next;
  Level* lv=&m->levels[side][tx->price];
  order->position=m->executed;
  order->account=tx->account;
  order->remaining=remaining;
  order->next=NIL;
  order->prev=lv->tail;
  if(lv->tail!=NIL)m->orders[lv->tail].next=slot;else lv->head=slot;
  lv->tail=slot;
  m->live++;
#if TC_COLLATERAL
  co_agg_add(m->agg[tx->account],side,remaining,tx->price);  // the rested remainder joins the taker's sums
#endif
  o->rested=remaining;
  if(side==BID) {
    if(m->best_bid==NIL||tx->price>m->best_bid)m->best_bid=tx->price;
  } else {
    if(m->best_ask==NIL||tx->price<m->best_ask)m->best_ask=tx->price;
  }
  return OK;
#endif
}
// tc::apply_event (format B) without the hash: the outcome's first 32 bytes
// and the market, at stream position `position`.
static __device__ __noinline__ void walk_event(MarketState* m,const TxVector* tx,uint64_t position,Outcome* out,
                                               FillRecord* fills,uint32_t& k) {
  Outcome o;
  m->executed=position-1;
  o.position=++m->executed;
  o.status=STATUS_ACCEPTED;
  o.reason=OK;
  o.pad[0]=0;
  o.pad[1]=0;
  o.fills=0;
  o.filled=0;
  o.rested=0;
  o.notional=0;
  for(int i=0;i<32;++i)o.digest[i]=0;
  uint8_t reason=validate(m,tx);
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS && TC_MAKER_SLOTS
  reason=walk_slot_reason(tx,reason);  // M8 rule 1 (above)
#endif
#if TC_COLLATERAL
  // Edits 4 and 5: tc's do_cancel releases the cancelled remainder from the sums; a deposit or
  // withdraw (ops 8, 9) is tc's do_cash, in its place in the window.
  if(reason==OK)reason=tx->op==OP_LIMIT?walk_limit(m,tx,&o,fills,k):tx->op==OP_CANCEL?do_cancel(m,tx,&o):do_cash(m,tx,&o,nullptr);
#else
  if(reason==OK)reason=tx->op==OP_LIMIT?walk_limit(m,tx,&o,fills,k):do_cancel(m,tx,&o);
#endif
  if(reason!=OK) {
    o.status=STATUS_REJECTED;
    o.reason=reason;
  }
  *out=o;
}
// The event's leaf, as apply_event hashes it: domain, request hash, fills, outcome head.
template<unsigned Records>
static __device__ __noinline__ void walk_leaf_fixed(const uint8_t* request, const FillRecord* fills, Outcome* o) {
  static_assert(sizeof(FillRecord) == 24 && offsetof(Outcome, digest) == 32);
  const auto* fill = reinterpret_cast<const uint8_t*>(fills);
  const auto* head = reinterpret_cast<const uint8_t*>(o);
  sha_fixed_words<16 + 6 * Records>(EVENT_LEAF_B1, [&](unsigned i) {
    if (i < 8) return request ? sha_load_be(request + i * 4) : 0u;
    if (i < 8 + 6 * Records) return sha_load_be_aligned(fill + (i - 8) * 4);
    return sha_load_be_aligned(head + (i - 8 - 6 * Records) * 4);
  }, o->digest);
}

static __device__ __noinline__ void walk_leaf_stream(const uint8_t* request, const FillRecord* fills,
                                                      Outcome* o, uint32_t records) {
  Sha256 h;
  leaf_begin(&h, request);
  for (uint32_t j = 0; j < records; ++j) sha_update(&h, &fills[j], sizeof(FillRecord));
  sha_update(&h, o, 32);
  sha_final(&h, o->digest);
}

TC_FN void walk_leaf_records(const uint8_t* request, const FillRecord* fills, Outcome* o, uint32_t records) {
  switch (records) {
    case 0: return walk_leaf_fixed<0>(request, fills, o);
    case 1: return walk_leaf_fixed<1>(request, fills, o);
    case 2: return walk_leaf_fixed<2>(request, fills, o);
    default: return walk_leaf_stream(request, fills, o, records);
  }
}

static __device__ __noinline__ void walk_leaf(const uint8_t* request, const FillRecord* fills, Outcome* o) {
  walk_leaf_records(request, fills, o, o->fills);
}
#if TC_CREDIT
// A withdraw carries its recovery in the outcome head and has no fill records.
static __device__ __noinline__ void walk_leaf_of(const TxVector& tx, const uint8_t* request, const FillRecord* fills, Outcome* o) {
  walk_leaf_records(request, fills, o, tx.op == OP_LIMIT ? o->fills : 0);
}
#endif
#if TC_CB_INERT_FULL_MARKET && TC_COLLATERAL && !TC_MAKER_SLOTS && TC_ENGINE
__device__ unsigned long long inert_market_windows, inert_market_trades;
extern "C" __global__ void tc_live_sink_inert_market_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    out[0] = inert_market_windows;
    out[1] = inert_market_trades;
  }
}

// Prove every row inert on the same opening state. Once proved, induction in
// stream order makes that opening state the exact input to every decision
// except for its already-assigned position. Until then only scratch is written.
template<uint32_t Tile, typename IdleWork>
static __device__ __noinline__ bool walk_inert_full_window(MarketState& m, const TxVector* trades,
    const uint8_t (*requests)[32], const uint64_t* positions, uint32_t count,
    WalkWork<Tile>& work, GridGroup grid, IdleWork idle) {
  if (m.live != ORDERS || m.free_head != NIL || count < engine::INDEX_MIN || count > Tile) return false;
  constexpr uint32_t UNCERTAIN = 1, HAS_CANCEL_LOOKUP = 2, CANCEL_LOOKUP = UINT32_MAX;
  const uint32_t rank = grid.rank(), lanes = grid.size();
  if (!rank) work.inert_flags = 0;
  grid.sync();
  bool uncertain = false, has_cancel_lookup = false;
  for (uint32_t i = rank; i < count; i += lanes) {
    const auto& tx = trades[i];
    uint32_t reason = validate(&m, &tx);
    if (reason == OK) {
      if (tx.op == OP_LIMIT) {
        // Scalar admission runs before the fill or rest. A denied crossing
        // order is inert too. An admitted crossing order needs the matcher.
        reason = co_admits(&m, &tx, ORDERS);
        if (reason == OK) {
          const uint32_t best = tx.side == BID ? m.best_ask : m.best_bid;
          if (best != NIL && (tx.side == BID ? best <= tx.price : best >= tx.price)) uncertain = true;
          else reason = REMAINDER_DROPPED;
        }
      } else if (tx.op == OP_CANCEL) {
        if (m.levels[tx.side][tx.price].head == NIL) reason = NOT_FOUND;
        else { reason = CANCEL_LOOKUP; has_cancel_lookup = true; }
      } else {
        uncertain = true;
      }
    }
    work.fill_start[i] = reason;
  }
  const bool block_uncertain = __syncthreads_or(uncertain);
  const bool block_cancel_lookup = __syncthreads_or(has_cancel_lookup);
  if (!threadIdx.x && (block_uncertain || block_cancel_lookup))
    atomicOr(&work.inert_flags, (block_uncertain ? UNCERTAIN : 0) | (block_cancel_lookup ? HAS_CANCEL_LOOKUP : 0));
  grid.sync();
  const uint32_t flags = work.inert_flags;
  if (flags & UNCERTAIN) return false;

  if (flags & HAS_CANCEL_LOOKUP) {
    // Index every physical slot. Absence is enough to reject a cancel and
    // presence means the scalar level/owner rule must decide.
    auto& index = work.engine.index;
    engine::index_clear(&index, rank, lanes);
    grid.sync();
    for (uint32_t slot = rank; slot < ORDERS; slot += lanes)
      engine::index_insert_position(&index, slot, m.orders[slot].position);
    grid.sync();
    bool resolving_cancel = false;
    for (uint32_t i = rank; i < count; i += lanes) {
      if (work.fill_start[i] != CANCEL_LOOKUP) continue;
      const auto& tx = trades[i];
      uint32_t slot = NIL;
      for (uint32_t h = engine::slot_home(tx.target);; h = (h + 1) & (engine::HSIZE - 1)) {
        const uint32_t entry = index.table[h];
        if (!entry) break;
        if (m.orders[entry - 1].position == tx.target) { slot = cancel_slot(&m, &tx); break; }
      }
      if (slot == NIL) work.fill_start[i] = NOT_FOUND;
      else if (m.orders[slot].account != tx.account) work.fill_start[i] = NOT_OWNER;
      else resolving_cancel = true;
    }
    if (__syncthreads_or(resolving_cancel) && !threadIdx.x) atomicOr(&work.inert_flags, UNCERTAIN);
    grid.sync();
    if (work.inert_flags & UNCERTAIN) return false;
  }

  // Preserve the engine's idle-block authentication contract. The first CTA
  // can start hashing while the other CTAs do that work.
  if (rank >= blockDim.x) idle(rank - blockDim.x, lanes - blockDim.x);
  for (uint32_t i = rank; i < count; i += lanes) {
    Outcome o{};
    o.position = positions[i];
    o.reason = uint8_t(work.fill_start[i]);
    o.status = o.reason == REMAINDER_DROPPED ? STATUS_ACCEPTED : STATUS_REJECTED;
    walk_leaf(requests[i], work.fills, &o);
    work.outcomes[i] = o;
    work.fill_start[i] = 0;
  }
#if TC_CB_FOREGROUND_PROJECTION
  if (!rank) foreground_done(idle, 0);
#endif
  grid.sync();
  if (!rank) {
    m.executed = positions[count - 1];
    work.fill_count = work.error = 0;
    ++inert_market_windows;
    inert_market_trades += count;
  }
  grid.sync();
  return true;
}
#endif
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS && TC_MAKER_SLOTS
// M8 rules 2 and 3 (above), after a window's walk on the market of `s`: its `n` fills, in
// fill order. One thread.
static __device__ __noinline__ void walk_slots_after(slots::SlotMarket& s,const FillRecord* fills,uint32_t n) {
  if(!n)return;
#ifndef TC_BREAK_WALK_SLOTS_LAST_FILL
  s.bank.last_fill=slots::OptPrice{uint16_t(fills[n-1].price),1};
#endif  // broken build TC_BREAK_WALK_SLOTS_LAST_FILL (M8 prediction W1): last_fill never written
#ifndef TC_BREAK_WALK_SLOTS_KEEP_QUOTE
  for(uint32_t j=0;j<n;++j) {
    const uint64_t id=fills[j].maker_position;
    if(!(id&slots::SLOT_BIT))continue;
    slots::SlotRecord& rec=s.bank.slots[slots::quote_slot(id)];
    for(uint32_t q=0;q<rec.nquotes;++q) {
      if(rec.quotes[q].id!=id)continue;
      // slots::record_drop_quote (requests.cuh), when the quote has left the book
      if(slots::find_order(s.market,rec.quotes[q].side,rec.quotes[q].price,id)==NIL) {
        uint32_t out=0;
        for(uint32_t i=0;i<rec.nquotes;++i)if(rec.quotes[i].id!=id)rec.quotes[out++]=rec.quotes[i];
        for(uint32_t i=out;i<rec.nquotes;++i)rec.quotes[i]=slots::SlotQuote{0,0,0,0,0};
        rec.nquotes=uint8_t(out);
      }
      break;
    }
  }
#endif  // broken build TC_BREAK_WALK_SLOTS_KEEP_QUOTE (M8 prediction W2): emptied slot quotes keep their records
}
#endif
#endif  // !TC_UNIFIED
#if TC_UNIFIED
// The unified engine's walk (the unified contract; slice U1b): lane 0 applies the window's
// trades and cash requests to the engine one after another, each at its stream position (the engine's count, the
// chain's position, set to position - 1 before it: the window's other events took the positions between), its section
// by its market field, by uni::apply_request with the leaf deferred; its fill records are handed out into work.fills
// (uni::fills_out: fill_start and fill_count as the market walk's, for the row proofs). Then every lane hashes the
// window's event leaves (uni::event_leaf over each event's fill records: the bytes apply_request's inline leaf hashes),
// as the market walk's leaf pass (walk_leaf) does: lane 0 alone hashed them until 11 December, two or three SHA-256
// blocks a request, serially (card run 12110400). `marks`: the state's run of marks (auth::unified_marks: null when the
// kept trees no longer follow, then rebuilt whole at the next root). The engine's lanes, a section a lane, are U3's.
template<uint32_t Tile,typename Group,typename IdleWork=NoIdleWork>
__device__ __noinline__ bool walk_window(uni::Engine& m,const TxVector* trades,const uint8_t (*requests)[32],
    const uint64_t* positions,uint32_t count,WalkWork<Tile>& work,Group group,uni::Touched* marks) {
  if(!group.rank()) {
    work.error=count>Tile;
    uni::fills_out.records=work.fills; uni::fills_out.count=0; uni::fills_out.capacity=uni::WINDOW_FILL_BOOKS*ORDERS+Tile;
    uni::fills_out.overflow=0;
    if(!work.error)for(unsigned i=0;i<count;++i) {
      work.fill_start[i]=uni::fills_out.count;
      m.executed=positions[i]-1;
      uni::apply_request(&m,&trades[i],&work.outcomes[i],requests[i],marks,false);
    }
    work.fill_count=uni::fills_out.count;
    if(uni::fills_out.overflow)work.error=1;   // (at most WINDOW_FILL_BOOKS x ORDERS + count fills: never)
    uni::fills_out.records=nullptr;
  }
  group.sync();
  if(work.error)return false;
  for(unsigned i=group.task_rank();i<count;i+=group.size()) {
    const uint32_t end=i+1<count?work.fill_start[i+1]:work.fill_count;
    uni::event_leaf(requests[i],work.fills+work.fill_start[i],end-work.fill_start[i],&work.outcomes[i]);
  }
  group.sync();
  return true;
}
#else
// The walk of `count` trades on `m`, in order (lane 0), then their leaves (all
// lanes), into work.outcomes. All lanes of the group enter.
template<uint32_t Tile,typename Group,typename IdleWork=NoIdleWork>
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
// P4.8: map_end / map_owner, the book check's map of m as it is now (null: none; the engine then
// builds its index by levels).
__device__ __noinline__ bool walk_window(MarketState& m,const TxVector* trades,const uint8_t (*requests)[32],
    const uint64_t* positions,uint32_t count,WalkWork<Tile>& work,Group group,
    const BookJump* map_end=nullptr,const uint32_t* map_owner=nullptr,IdleWork idle={},bool private_plain_book=false) {
#else
__device__ __noinline__ bool walk_window(MarketState& m,const TxVector* trades,const uint8_t (*requests)[32],
    const uint64_t* positions,uint32_t count,WalkWork<Tile>& work,Group group) {
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  unsigned long long d0;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(d0));
#endif
#if defined(TC_ENGINE) && TC_ENGINE
  // The engine: the same writes as the loop below (engine/window.cuh window).
  if(!group.rank())work.error=count>Tile;
  group.sync();
  if(work.error)return false;
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
  {
    engine::Options o=engine::runtime_options();o.map_end=map_end;o.map_owner=map_owner;
    o.private_plain_book=private_plain_book;
    engine::window<Tile>(&m,trades,positions,count,work.fills,work.outcomes,work.fill_start,&work.fill_count,&work.engine,group,o,idle);
  }
#else
  engine::window<Tile>(&m,trades,positions,count,work.fills,work.outcomes,work.fill_start,&work.fill_count,&work.engine,group,
                       engine::runtime_options());
#endif
#else
  if(!group.rank()) {
    work.error=count>Tile;uint32_t k=0;
    if(!work.error)for(unsigned i=0;i<count;++i) {
      work.fill_start[i]=k;
      walk_event(&m,&trades[i],positions[i],&work.outcomes[i],work.fills,k);
    }
    work.fill_count=k;
  }
  group.sync();
  if(work.error)return false;
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  unsigned long long d1;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(d1));
#endif
#if TC_CREDIT
  for(unsigned i=group.task_rank();i<count;i+=group.size())
    walk_leaf_of(trades[i],requests[i],work.fills+work.fill_start[i],&work.outcomes[i]);
#else
  for(unsigned i=group.task_rank();i<count;i+=group.size())walk_leaf(requests[i],work.fills+work.fill_start[i],&work.outcomes[i]);
#endif
  group.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if(!group.rank()){unsigned long long d2;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(d2));work.diag_walk=d1-d0;work.diag_leaves=d2-d1;}
#endif
  return true;
}
#endif  // TC_UNIFIED
} // namespace tc::parallel
