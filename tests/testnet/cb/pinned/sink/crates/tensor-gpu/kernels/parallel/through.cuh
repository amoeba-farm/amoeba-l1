#pragma once
// Matching a run of a window's events THROUGH its cancels, instead of cutting
// the window at each one. The rules are tc.cuh's; this decides the same fills.
//
// On one price level a line of resting orders (the makers) is taken from the
// front by the run's takers. Each maker gets three numbers before any matching,
// all counted in lots of taking that have reached that level:
//   stock    what it has;
//   arrive   the taking that had reached the level when it joined (0 if it was
//            resting before the run);
//   leave    the taking that had reached the level when it was cancelled
//            (never, if it was not).
// With x where the maker ahead finished:
//   start = max(x, arrive)     end = max(start, min(start + stock, leave))
// A taker owns [before, before + wanted) of the level's taking and trades with
// every maker whose [start, end) overlaps it. Levels go best price first; what
// a taker wants at a level is what the better levels left it.
//
// The scan (through_scan) only reads the market and writes what it found: every
// event's outcome and fill records. Whoever applies them replays each event
// with through_agrees first, which walks the book the way tc::do_limit does
// and looks a cancel's order up the way tc::do_cancel does, and compares:
// neither a fill nor a found order is taken on trust. A difference sends the
// rest of the run to tc::apply_event. So does a run whose end the scan moved
// anywhere but earlier (the callers keep the planned end and check).
//
// What a run may hold: limit orders of one side (the takers), cancels of either
// side, and limit orders of the other side that do not trade on arrival. A run
// ends before a malformed event and before a limit on the makers' side that
// would trade with the book. A window some balance could overflow in, a run
// that might not find a free slot for every remainder, and a taker with more
// fills than a fill row holds go to tc::apply_event one event at a time.
#include "market.cuh"

namespace tc::parallel {
// Why a run was matched the way it was. SCAN: by the scan. The others: one at
// a time by tc::apply_event, because it was a single event; because a free slot
// for every remainder could not be shown; because a replay disagreed with the
// scan; because a balance was too near its bound; because a fill row was full.
#if !TC_UNIFIED
// (TC_UNIFIED: the scan bound over MarketState is not compiled; the sections run on the scalar walk until U3.)
enum ScanFallback : uint32_t { SCAN=0, SCAN_SMALL=1, SCAN_CAPACITY=2,
  SCAN_UNSUPPORTED=3, SCAN_BALANCE_BOUND=4, SCAN_FILL_SCRATCH=5 };
enum ThroughKind : uint32_t { T_IDLE=0, T_TAKER=1, T_JOIN=2, T_MAKER_CANCEL=3, T_TAKER_CANCEL=4 };
constexpr uint32_t THROUGH_LANES = 32;                    // one warp, and the largest window
constexpr uint32_t THROUGH_SELLERS = ORDERS + THROUGH_LANES; // the most makers one level can show a run
constexpr uint32_t RESTED_IN_RUN = 0x80000000u;           // a handle: the order event (handle & 31) of this window left resting
constexpr uint64_t NEVER = ~0ull;

struct ThroughRun {
  // The window: which events are well formed, which of those are limit
  // orders, which of those are asks, and the quantity of all the limits.
  uint32_t valid, limits, asks, unsafe;
  uint64_t quantity;
  // The run in hand. reason: zero while the scan has it.
  uint32_t begin, end, takers, reason, full, refused, cut_short, pad;
  uint64_t executed;  // the market's position when the run began
  // By lane (event begin + lane).
  uint32_t kind[THROUGH_LANES], want[THROUGH_LANES], seller_of[THROUGH_LANES], by_target[THROUGH_LANES];
  uint64_t before[THROUGH_LANES], named[THROUGH_LANES];
  // By event of the window: the order a cancel names, when it found one. A slot
  // of the book the run began on, or RESTED_IN_RUN | event.
  uint32_t removes[THROUGH_LANES];
  uint32_t joins[TICKS / 32];  // levels (by rank) where an order joins the makers in this run
  // The makers of the level in hand, in line order. s_low: where the maker
  // starts in the level's taking, capped at all of it; it gives s_take from there.
  uint32_t sellers;
  uint32_t s_slot[THROUGH_SELLERS], s_stock[THROUGH_SELLERS], s_account[THROUGH_SELLERS];
  uint32_t s_take[THROUGH_SELLERS], s_cancel[THROUGH_SELLERS], s_join[THROUGH_SELLERS];
  uint64_t s_position[THROUGH_SELLERS], s_low[THROUGH_SELLERS];
};
// Scratch for one window. MarketWork's `outcomes` hold every event's outcome;
// `fills` every scanned event's fill records in order. `reason` is zero when
// the scan matched the whole window, so that every row of `fills` is filled in.
template<unsigned Tile,unsigned MaxFills> struct ScanWork : MarketWork<Tile> {
  FillRecord fills[Tile][MaxFills];
  uint32_t reason, runs[6];
  ThroughRun run;
};

TC_FN uint64_t lower(uint64_t a,uint64_t b){return a<b?a:b;}
TC_FN uint64_t higher(uint64_t a,uint64_t b){return a>b?a:b;}
// Every lane of the warp calls these together.
TC_FN uint64_t running_total(uint64_t value,unsigned lane) {
  for(unsigned d=1;d<THROUGH_LANES;d*=2){uint64_t earlier=__shfl_up_sync(0xffffffffu,value,d);if(lane>=d)value+=earlier;}
  return value;
}
TC_FN uint32_t running_highest(uint32_t value,unsigned lane) {
  for(unsigned d=1;d<THROUGH_LANES;d*=2){uint32_t earlier=__shfl_up_sync(0xffffffffu,value,d);if(lane>=d&&earlier>value)value=earlier;}
  return value;
}
TC_FN uint32_t highest(uint32_t value) {
  for(unsigned d=THROUGH_LANES/2;d;d/=2){uint32_t other=__shfl_xor_sync(0xffffffffu,value,d);if(other>value)value=other;}
  return value;
}
TC_FN uint32_t lowest(uint32_t value) {
  for(unsigned d=THROUGH_LANES/2;d;d/=2){uint32_t other=__shfl_xor_sync(0xffffffffu,value,d);if(other<value)value=other;}
  return value;
}

// One thread. What the window holds, before any of it is matched.
template<typename Work>
TC_FN void through_survey(const MarketState& m,const TxVector* events,unsigned count,Work& w) {
  auto& t=w.run;t.valid=t.limits=t.asks=t.unsafe=0;t.quantity=0;
  for(unsigned i=0;i<count;++i) {
    if(validate(&m,&events[i])!=OK)continue;
    t.valid|=1u<<i;
    if(events[i].op!=OP_LIMIT)continue;
    t.limits|=1u<<i;if(events[i].side==ASK)t.asks|=1u<<i;
    t.quantity+=events[i].qty;
  }
}
// Every thread of the group. No account can move by more than the window's
// whole limit quantity (in cash: times the top price), whatever the order of
// its fills. If every balance has that much room, no fill of this window can
// overflow and tc's preflight cannot refuse one. Otherwise tc decides each event.
#if TC_COLLATERAL
// Collateral (spec section 5.1, the step skip): an order of q lots at limit p
// can lower its owner's free collateral by at most k*q*p (a buy) or k*q*(T-p)
// (a sell), and nobody else's event lowers it. If every account's sum of these
// over its limit orders in the window is within its free collateral at the
// window's start, tc admits every one of them, so the scan stands in for tc's
// check; otherwise tc decides each event (as the overflow bound did). A deposit
// or withdraw in the window, or an event tc refuses, sends it to tc too.
template<typename Work,typename Group>
TC_FN void through_bound(const MarketState& m,const TxVector* events,unsigned count,Work& w,Group group) {
  bool tight=false;
#if TC_RANGES
  if (m.ranged_resting) tight = true;
  for (unsigned i=group.rank(); i<count; i+=group.size())
    if ((events[i].op==OP_LIMIT && events[i].pad) || (events[i].account==m.rterms.pool && m.pool_e_bound)) tight=true;
#endif
  for(unsigned a=group.rank();a<ACCOUNTS;a+=group.size()) {
    __int128 bound=0;
    for(unsigned i=0;i<count;++i) {
      const TxVector& tx=events[i];
      if(tx.op!=OP_LIMIT&&tx.op!=OP_CANCEL){tight=true;continue;}
      if(tx.account!=a||tx.op!=OP_LIMIT)continue;
      if(validate(&m,&tx)!=OK){tight=true;continue;}
      bound+=(__int128)market_k(m)*tx.qty*(tx.side==BID?(int64_t)tx.price:CO_TOP-(int64_t)tx.price);
    }
#ifdef TC_BREAK_CO_SKIP_ALWAYS
    (void)bound;  // Broken build: the bound never sends a window to tc's check.
#else
    if(bound>0&&bound>co_free_of(&m,a))tight=true;
#endif
  }
  if(tight)atomicExch(&w.run.unsafe,1u);
}
#else
template<typename Work,typename Group>
TC_FN void through_bound(const MarketState& m,Work& w,Group group) {
  const int64_t lots=int64_t(w.run.quantity),cash=int64_t(w.run.quantity*(TICKS-1));
  bool tight=false;
  for(unsigned a=group.rank();a<ACCOUNTS;a+=group.size()) {
    const auto& b=m.accounts[a];
    tight|=b.net_lots>INT64_MAX-lots||b.net_lots<INT64_MIN+lots||b.cash_ticks>INT64_MAX-cash||b.cash_ticks<INT64_MIN+cash;
  }
  if(tight)atomicExch(&w.run.unsafe,1u);
}
#endif
// One thread. The run that starts at `begin`, on the book as it stands.
template<typename Work>
TC_FN void through_plan(const MarketState& m,const TxVector* events,unsigned begin,unsigned count,Work& w) {
  auto& t=w.run;
  unsigned end=begin+1,takers=BID,limits=0;
  if(t.valid>>begin&1) {
    // The first limit that would trade with the book names the takers' side
    // (failing one, the first limit does). A later limit on the other side that
    // would trade with the book ends the run. So does a malformed event.
    bool named=false,crossed=false;
    unsigned stretch=begin;
    while(stretch<count&&(t.valid>>stretch&1))++stretch;
    for(unsigned i=begin;i<stretch&&!crossed;++i) {
      if(!(t.limits>>i&1))continue;
      const unsigned side=t.asks>>i&1;const uint32_t best=side==BID?m.best_ask:m.best_bid;
      crossed=best!=NIL&&(side==BID?events[i].price>=best:events[i].price<=best);
      if(!named||crossed){takers=side;named=true;}
    }
    for(end=begin;end<stretch;++end) {
      if(!(t.limits>>end&1))continue;
      const unsigned side=t.asks>>end&1;const uint32_t best=side==BID?m.best_ask:m.best_bid;
      if(side!=takers&&best!=NIL&&(side==BID?events[end].price>=best:events[end].price<=best))break;
      ++limits;
    }
  }
  t.begin=begin;t.end=end;t.takers=takers;t.full=t.refused=0;t.executed=m.executed;
  // tc drops a remainder when no slot is free; a scan must know every remainder finds one.
  t.reason=t.unsafe?SCAN_BALANCE_BOUND:end-begin<2?SCAN_SMALL:limits>ORDERS-m.live?SCAN_CAPACITY:SCAN;
}

TC_FN void through_settle(ThroughRun& t,unsigned k,uint64_t arrive,uint64_t leave,uint64_t& x,uint64_t total) {
  uint64_t start=higher(x,arrive),full=start+t.s_stock[k];
  uint64_t end=leave==NEVER?full:higher(start,lower(full,leave));
  t.s_low[k]=lower(start,total);
  t.s_take[k]=uint32_t(lower(end,total)-t.s_low[k]);
  x=end;
}
// Lane 0. Walk one level's line and record its makers, then the orders that
// join it in this run. Positions rise along a line and the cancels that name
// this level arrive sorted, so one pass pairs them. The walk stops once the
// taking is covered and no cancel names an order further back.
TC_FN void through_level(const MarketState& m,const TxVector* run,const uint64_t* positions,ThroughRun& t,
    uint32_t makers,uint32_t price,uint64_t total,uint32_t cancels,uint32_t joins) {
  uint32_t k=0,at=0,targets=__popc(cancels);
  uint64_t x=0,plain=0;
  auto record=[&](uint32_t slot,uint64_t position,uint32_t account,uint32_t stock,uint64_t arrive,uint32_t joined) {
    // The cancels that name this order: the first by its owner, after it joined, is when it leaves.
    uint32_t cancel=NIL;
    for(;at<targets&&t.named[t.by_target[at]]==position;++at) {
      uint32_t j=t.by_target[at];
      if(joined!=NIL&&j<joined)continue; // names a position no order has yet
      t.seller_of[j]=k;
      if(cancel==NIL&&run[j].account==account)cancel=j;
    }
    t.s_slot[k]=slot;t.s_position[k]=position;t.s_account[k]=account;t.s_stock[k]=stock;
    t.s_cancel[k]=cancel;t.s_join[k]=joined;
    if(cancel==NIL)plain+=stock;
    through_settle(t,k,arrive,cancel==NIL?NEVER:t.before[cancel],x,total);
    ++k;
  };
  const Level& level=m.levels[makers][price];
  // A target past the line's last order names no resting order: it does not keep the walk going.
  uint32_t on_line=0;
  if(level.tail!=NIL)while(on_line<targets&&t.named[t.by_target[on_line]]<=m.orders[level.tail].position)++on_line;
  for(uint32_t slot=level.head;slot!=NIL;slot=m.orders[slot].next) {
    const Order& order=m.orders[slot];
    while(at<on_line&&t.named[t.by_target[at]]<order.position)++at;
    if(plain>=total) {
      if(at>=on_line)break;
      if(t.named[t.by_target[at]]!=order.position)continue;
    }
    record(slot,order.position,order.account,order.remaining,0,NIL);
  }
  for(uint32_t mask=joins;mask;mask&=mask-1) {
    unsigned j=__ffs(mask)-1;
    while(at<targets&&t.named[t.by_target[at]]<positions[j])++at;
    record(NIL,positions[j],run[j].account,run[j].qty,t.before[j],j);
  }
  t.sellers=k;
}

// The 32 lanes of one warp; `lane` is each one's number. Lane i holds event
// t.begin + i. Reads the market, writes every event's outcome (but its digest),
// its fill records and, for a cancel that found its order, a handle to it. On
// return t.end is the end the scan stands by: an order joining the makers that
// would trade on arrival, with what an earlier taker of this run left resting,
// ends the run before itself. t.full is set when a taker had more fills than a
// row holds; nothing recorded counts then.
template<typename Work>
__device__ __noinline__ void through_scan(const MarketState& m,const TxVector* events,const uint64_t* positions,
    Work& w,const unsigned lane) {
  auto& t=w.run;
  const unsigned begin=t.begin,takers=t.takers,makers=takers^1;
  const unsigned row=sizeof(w.fills[0])/sizeof(FillRecord);
  // Rank 0 is the makers' best possible price; a taker of rank r reaches ranks <= r.
  auto rank=[takers](uint32_t price){return takers==BID?price:TICKS-1-price;};
  unsigned end=t.end;
  for(;;) {
    const unsigned n=end-begin;
    uint32_t kind=T_IDLE,want=0,r=0,price=0,account=0,side=0,qty=0,removes=NIL;
    uint64_t named=0;
    Outcome out={};
    if(lane<n) {
      const TxVector& tx=events[begin+lane];
      out.position=positions[begin+lane];out.status=STATUS_ACCEPTED;
      price=tx.price;account=tx.account;side=tx.side;qty=tx.qty;r=rank(price);
      if(tx.op==OP_LIMIT){kind=side==takers?T_TAKER:T_JOIN;if(kind==T_TAKER)want=qty;else out.rested=qty;}
      else {kind=side==takers?T_TAKER_CANCEL:T_MAKER_CANCEL;named=tx.target;}
    }
    static_assert(TICKS==32*THROUGH_LANES,"t.joins has one word a lane: the lanes clear it between them");
    t.joins[lane]=0;t.seller_of[lane]=NIL;
    __syncwarp();
    if(kind==T_JOIN)atomicOr(&t.joins[r/32],1u<<(r%32));
    unsigned first_join=lowest(kind==T_JOIN?r:TICKS);
    __syncwarp();
    bool done=false,full=false;
    uint32_t best=makers==ASK?m.best_ask:m.best_bid;
    unsigned cursor=best==NIL?TICKS:rank(best);
    if(first_join<cursor)cursor=first_join;
    for(;;) {
      unsigned far=highest(kind==T_TAKER&&want?r+1:0);
      unsigned level=TICKS;
      while(cursor<far) {
        unsigned probe=cursor+lane;
        bool occupied=probe<far&&(m.levels[makers][rank(probe)].head!=NIL||(t.joins[probe/32]>>(probe%32)&1));
        unsigned found=__ballot_sync(0xffffffffu,occupied);
        if(found){level=cursor+__ffs(found)-1;break;}
        cursor+=THROUGH_LANES;
      }
      if(level==TICKS)break;
      cursor=level+1;
      const uint32_t p=rank(level); // rank is its own inverse
      uint64_t demand=kind==T_TAKER&&r>=level?want:0;
      uint64_t through=running_total(demand,lane),before=through-demand;
      uint64_t total=__shfl_sync(0xffffffffu,through,THROUGH_LANES-1);
      uint32_t cancels=__ballot_sync(0xffffffffu,kind==T_MAKER_CANCEL&&r==level);
      uint32_t joins=__ballot_sync(0xffffffffu,kind==T_JOIN&&r==level);
      t.before[lane]=before;
      if(cancels) {
        // Sort this level's cancels by the position they name: each finds its own place.
        const bool here=kind==T_MAKER_CANCEL&&r==level;
        if(here)t.named[lane]=named;
        __syncwarp();
        if(here) {
          uint32_t place=0;
          for(uint32_t c=cancels;c;c&=c-1){unsigned j=__ffs(c)-1;place+=t.named[j]<named||(t.named[j]==named&&j<lane);}
          t.by_target[place]=lane;
        }
      }
      __syncwarp();
      if(!lane)through_level(m,events+begin,positions+begin,t,makers,p,total,cancels,joins);
      __syncwarp();
      if(demand) {
        // The makers whose stretch of the taking overlaps this taker's, in line order.
        const uint64_t low=before,high=before+demand;
        unsigned lo=0,hi=t.sellers;
        while(lo<hi){unsigned mid=(lo+hi)/2;if(t.s_low[mid]+t.s_take[mid]>low)hi=mid;else lo=mid+1;}
        for(unsigned k=lo;k<t.sellers&&t.s_low[k]<high;++k) {
          if(!t.s_take[k])continue;
          if(out.fills==row){full=true;break;}
          uint32_t part=uint32_t(lower(high,t.s_low[k]+t.s_take[k])-higher(low,t.s_low[k]));
          w.fills[begin+lane][out.fills++]={t.s_position[k],t.s_account[k],p,part,0};
          out.filled+=part;out.notional+=uint64_t(part)*p;want-=part;
        }
      }
      if(kind==T_MAKER_CANCEL&&r==level) {
        done=true;
        unsigned k=t.seller_of[lane];
        if(k==NIL){out.status=STATUS_REJECTED;out.reason=NOT_FOUND;}
        else {
          uint64_t start=t.s_low[k],stock=t.s_stock[k],reached=lower(start+stock,before);
          uint64_t sold=reached>start?reached-start:0;
          bool gone=(t.s_cancel[k]!=NIL&&t.s_cancel[k]<lane)||sold>=stock;
          if(gone){out.status=STATUS_REJECTED;out.reason=NOT_FOUND;}
          else {
            removes=t.s_slot[k]!=NIL?t.s_slot[k]:RESTED_IN_RUN|(begin+t.s_join[k]);
            if(t.s_account[k]!=account){out.status=STATUS_REJECTED;out.reason=NOT_OWNER;}
            else out.rested=uint32_t(stock-sold);
          }
        }
      }
      if(kind==T_JOIN&&r==level)done=true;
      __syncwarp();
    }
    // The cancels no level above settled: of the takers' own side, and of the
    // makers' side where no taking arrived. Nothing is taken from those orders
    // in this run, so each cancel finds its own order and counts the owner's
    // earlier cancels of it: those that came after the order existed. A cancel
    // that named the position before any order had it found nothing and
    // removed nothing (through_level skips such cancels the same way).
    t.kind[lane]=kind;t.want[lane]=want;
    __syncwarp();
    if((kind==T_TAKER_CANCEL||kind==T_MAKER_CANCEL)&&!done) {
      uint32_t handle=NIL,stock=0,owner=0;
      unsigned since=0; // the first lane after the order exists: an earlier cancel named a position no order had
      if(named>t.executed) {
        // Only an order of this run can have that position.
        for(unsigned j=0;j<lane;++j) {
          if(positions[begin+j]!=named)continue;
          const TxVector& made=events[begin+j];
          if((t.kind[j]==T_TAKER||t.kind[j]==T_JOIN)&&made.side==side&&made.price==price) {
            handle=RESTED_IN_RUN|(begin+j);owner=made.account;stock=t.kind[j]==T_TAKER?t.want[j]:made.qty;since=j+1;
          }
          break;
        }
      } else {
        uint32_t slot=m.levels[side][price].head;
        while(slot!=NIL&&m.orders[slot].position<named)slot=m.orders[slot].next;
        if(slot!=NIL&&m.orders[slot].position==named){handle=slot;owner=m.orders[slot].account;stock=m.orders[slot].remaining;}
      }
      bool gone=handle==NIL||!stock;
      if(!gone)for(unsigned j=since;j<lane;++j) {
        const TxVector& other=events[begin+j];
        if((t.kind[j]==T_TAKER_CANCEL||t.kind[j]==T_MAKER_CANCEL)&&other.side==side&&other.price==price&&
           other.target==named&&other.account==owner){gone=true;break;}
      }
      if(gone){out.status=STATUS_REJECTED;out.reason=NOT_FOUND;}
      else {
        removes=handle;
        if(owner!=account){out.status=STATUS_REJECTED;out.reason=NOT_OWNER;}
        else out.rested=stock;
      }
    }
    bool any_full=__any_sync(0xffffffffu,full);
    // An order that joined the makers was matched as resting. That holds only
    // if no taker before it is left resting at a price it would trade with.
    uint32_t resting=running_highest(kind==T_TAKER&&want?r+1:0,lane);
    uint32_t ahead=__shfl_up_sync(0xffffffffu,resting,1);
    uint32_t broken=__ballot_sync(0xffffffffu,lane&&kind==T_JOIN&&ahead>r);
    if(any_full){if(!lane)t.full=1;break;}
    if(broken) {
      end=begin+__ffs(broken)-1;
      if(!lane)++t.cut_short;
      continue;
    }
    if(kind==T_TAKER)out.rested=want;
    if(lane<n){w.outcomes[begin+lane]=out;t.removes[begin+lane]=removes;}
    break;
  }
  if(!lane)t.end=end;
  __syncwarp();
}

TC_FN uint32_t through_slot(uint32_t handle,const uint32_t* rested) {
  return handle==NIL?NIL:handle&RESTED_IN_RUN?rested[handle&(THROUGH_LANES-1)]:handle;
}
// One thread. Would tc::apply_event, on this market, give event e what the
// scan recorded for it? A limit order is walked the way tc::do_limit takes it:
// best price first, each line from its head. Every fill record, the count, the
// totals and the remainder must be tc's. (tc's overflow preflight is not
// repeated: the window's balance bound stands in for it.) A cancel is looked up
// the way tc::do_cancel looks it up: along the named level's line from its
// head, for the position named, with no early stop. What the walk finds decides
// the answer; the slot the scan handed over counts only if it is the slot the
// walk found. Nothing here rests on a slot's own links or contents, which a
// freed slot keeps. `found` is that slot for a cancel that is accepted, and
// through_apply unlinks it and nothing else.
// Nothing the scan wrote is used as a bound or as an index before it is
// checked: a fill count above a row is a disagreement before any record is
// read, and a handle to an order of this run must name an earlier limit order
// of the run on the same level.
// `rested` gives, for each earlier event of the run, the slot its order rests
// in here (NIL when it left none, or the order has been cancelled). Whoever
// starts a replay sets every entry to NIL first.
template<typename Work>
TC_FN bool through_agrees(const MarketState& m,const TxVector* events,const uint64_t* positions,unsigned e,
    const Work& w,const uint32_t* rested,uint32_t& found) {
  const TxVector& tx=events[e];const Outcome& o=w.outcomes[e];const auto& t=w.run;
  found=NIL;
  if(o.position!=positions[e]||o.pad[0]||o.pad[1])return false;
  if(o.fills>sizeof(w.fills[0])/sizeof(FillRecord))return false;
  if(tx.op==OP_LIMIT) {
    if(o.status!=STATUS_ACCEPTED||o.reason!=OK)return false;
    uint32_t opp=tx.side^1,remaining=tx.qty,fills=0,filled=0;uint64_t notional=0;
    uint32_t price=opp==ASK?m.best_ask:m.best_bid;
    while(remaining&&price!=NIL&&(tx.side==BID?price<=tx.price:price>=tx.price)) {
      for(uint32_t slot=m.levels[opp][price].head;slot!=NIL&&remaining;slot=m.orders[slot].next) {
        const Order& maker=m.orders[slot];
        uint32_t take=remaining<maker.remaining?remaining:maker.remaining;
        if(fills==o.fills)return false;
        const FillRecord& fill=w.fills[e][fills++];
        if(fill.maker_position!=maker.position||fill.maker_account!=maker.account||fill.price!=price||
           fill.qty!=take||fill.pad)return false;
        remaining-=take;filled+=take;notional+=uint64_t(take)*price;
      }
      price=opp==ASK?(price+1==TICKS?NIL:price+1):(price==0?NIL:price-1);
    }
    return fills==o.fills&&filled==o.filled&&notional==o.notional&&remaining==o.rested&&(!remaining||m.free_head!=NIL);
  }
  if(o.fills||o.filled||o.notional)return false;
  uint32_t slot=m.levels[tx.side][tx.price].head;
  while(slot!=NIL&&m.orders[slot].position!=tx.target)slot=m.orders[slot].next;
  if(slot==NIL)return o.status==STATUS_REJECTED&&o.reason==NOT_FOUND&&!o.rested;
  const Order& order=m.orders[slot];
  if(order.account!=tx.account)return o.status==STATUS_REJECTED&&o.reason==NOT_OWNER&&!o.rested;
  if(o.status!=STATUS_ACCEPTED||o.reason!=OK||o.rested!=order.remaining)return false;
  const uint32_t handle=t.removes[e];
  if(handle!=NIL&&(handle&RESTED_IN_RUN)) {
    const uint32_t index=handle&(THROUGH_LANES-1);
    if(handle!=(RESTED_IN_RUN|index)||index<t.begin||index>=e)return false;
    const TxVector& made=events[index];
    if(made.op!=OP_LIMIT||made.side!=tx.side||made.price!=tx.price)return false;
  }
  if(through_slot(handle,rested)!=slot)return false;
  found=slot;return true;
}
// One thread, after through_agrees said yes. The book and the balances change
// exactly as tc::do_limit and tc::do_cancel change them, write for write, so
// the state is the one tc::apply_event leaves, slot for slot. `found` is what
// through_agrees gave for this event: a cancel unlinks that slot, never one
// read back through the scan's handle.
template<typename Work>
TC_FN void through_apply(MarketState& m,const TxVector* events,const uint64_t* positions,unsigned e,
    const Work& w,uint32_t* rested,uint32_t found) {
  const TxVector& tx=events[e];const Outcome& o=w.outcomes[e];
  rested[e]=NIL;
  if(tx.op==OP_LIMIT) {
    const uint32_t side=tx.side,opp=side^1;
    Balance* taker=&m.accounts[tx.account];
    for(uint32_t f=0;f<o.fills;++f) {
      const FillRecord& fill=w.fills[e][f];
      const uint32_t slot=m.levels[opp][fill.price].head;
      Order* maker_order=&m.orders[slot];
      int64_t lots=side==BID?int64_t(fill.qty):-int64_t(fill.qty);
#if TC_COLLATERAL
      int64_t cash=lots*int64_t(fill.price)*market_k(m);
      co_agg_add(m.agg[maker_order->account],opp,-int64_t(fill.qty),fill.price);
      Balance* maker=&m.accounts[maker_order->account];
      if(maker!=taker) {
        taker->net_lots+=lots;taker->collateral-=cash;
        maker->net_lots-=lots;maker->collateral+=cash;
      }
#else
      int64_t cash=lots*int64_t(fill.price);
      Balance* maker=&m.accounts[maker_order->account];
      if(maker!=taker) {
        taker->net_lots+=lots;taker->cash_ticks-=cash;
        maker->net_lots-=lots;maker->cash_ticks+=cash;
      }
#endif
      maker_order->remaining-=fill.qty;
      if(maker_order->remaining==0)unlink_order(&m,opp,fill.price,slot);
    }
    if(o.rested) {
      const uint32_t slot=m.free_head;
      Order* order=&m.orders[slot];
      m.free_head=order->next;
      Level* lv=&m.levels[side][tx.price];
      order->position=positions[e];order->account=tx.account;order->remaining=o.rested;
      order->next=NIL;order->prev=lv->tail;
      if(lv->tail!=NIL)m.orders[lv->tail].next=slot;else lv->head=slot;
      lv->tail=slot;m.live++;
#if TC_COLLATERAL
      co_agg_add(m.agg[tx.account],side,int64_t(o.rested),tx.price);
#endif
      if(side==BID){if(m.best_bid==NIL||tx.price>m.best_bid)m.best_bid=tx.price;}
      else {if(m.best_ask==NIL||tx.price<m.best_ask)m.best_ask=tx.price;}
      rested[e]=slot;
    }
  } else if(o.status==STATUS_ACCEPTED) {
    const uint32_t handle=w.run.removes[e];
#if TC_COLLATERAL
    co_agg_add(m.agg[tx.account],tx.side,-int64_t(m.orders[found].remaining),tx.price);
#endif
    unlink_order(&m,tx.side,tx.price,found);
    if(handle!=NIL&&(handle&RESTED_IN_RUN))rested[handle&(THROUGH_LANES-1)]=NIL;
  }
  m.executed=positions[e];
}
// One thread. The transcript digest tc::apply_event gives event e, from the
// recorded fills: the digest before it, the event, every fill in order, the
// outcome. `digest` is the stream's before the event and after it on return.
// False, with nothing read or written, for an outcome that claims more fills
// than a row holds: in a leader's window this runs beside the replays, before
// any of them has refused such an outcome, and must not read on its word.
#if TC_FORMAT_B
// Format B: event e's leaf (tc.cuh apply_event's bytes) from its request hash
// and the recorded fills. Nothing is chained.
template<typename Work>
TC_FN bool through_seal(const uint8_t* request,const TxVector& tx,unsigned e,Work& w) {
  (void)tx;Outcome& o=w.outcomes[e];Sha256 h;
  if(o.fills>sizeof(w.fills[0])/sizeof(FillRecord))return false;
  leaf_begin(&h,request);
  for(unsigned f=0;f<o.fills;++f)sha_update(&h,&w.fills[e][f],sizeof(FillRecord));
  sha_update(&h,&o,32);sha_final(&h,o.digest);
  return true;
}
#else
template<typename Work>
TC_FN bool through_seal(uint8_t* digest,const TxVector& tx,unsigned e,Work& w) {
  Outcome& o=w.outcomes[e];Sha256 h;
  if(o.fills>sizeof(w.fills[0])/sizeof(FillRecord))return false;
  sha_init(&h);sha_update(&h,digest,32);sha_update(&h,&tx,64);
  for(unsigned f=0;f<o.fills;++f)sha_update(&h,&w.fills[e][f],sizeof(FillRecord));
  sha_update(&h,&o,32);sha_final(&h,o.digest);
  for(unsigned j=0;j<32;++j)digest[j]=o.digest[j];
  return true;
}
#endif
#endif  // !TC_UNIFIED
} // namespace tc::parallel
