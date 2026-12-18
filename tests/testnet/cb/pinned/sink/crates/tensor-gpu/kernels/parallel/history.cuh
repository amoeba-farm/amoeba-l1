#pragma once
#include "auth.cuh"
#include "../protocol/core_b_checked_book.cuh"
#if TC_BOOK_ROOT_GRID
#include "book_check.cuh"
#endif
#include "../protocol/history.cuh"

namespace tc::parallel {
template<uint32_t R,uint32_t S,uint32_t H,uint32_t Tile> struct HistoryWork {
  ReplayWork<R,S,H,Tile> replay;
  consensus::HistoryResult status;
  uint32_t parent;
#if TC_MAKER_SLOTS
  uint8_t section_id[32];
#endif
  // Of the last validation: time in the state root, whether a root was computed,
  // and whether it had to hash the whole market.
  uint64_t hash_cycles;
  uint32_t hashed, rebuilt;
};
#if defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR
// With settlement (and slots) the node's replay no longer takes
// apply_with one event at a time on one thread. The node's events split into runs between barriers
// (an import: close, settle, oracle price, list row; a slot request; any kind whose handling is only
// in apply_with): a run is admitted (apply_with with the window's facts and the trades deferred, in
// order or by the parallel admission, wadmit::window, whose closed-market runs fall back to the
// in-order loop), its trades walked (walk_window), the market's position set past its non-trades; a
// barrier is applied by apply_with itself, as the scalar path does. The phase rule is apply_with's at
// every event: a close or settle row is an import, so a run never holds a phase change (and an import
// that is not the node's last event is MALFORMED, as before). Then every event is recorded again in
// order from the node's starting transcript (after its section) with its real outcome, and the kept
// trees are derived from the parent (an import resets them, as it does on the scalar path). As
// prefix.cuh walk_slots_window does for the leader's execution job (M8). The first event not APPLIED
// ends the replay with its admission, as the scalar loop's break does (the candidate is then not kept).
#if !(TC_SETTLEMENT && TC_S5A_WALK && TC_S5A_WINDOW && TC_FORMAT_B)
#error "TC_SETTLE_REPLAY_PAR: settlement on the S5a walk (format B)"
#endif
#if TC_MAKER_SLOTS && !(defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS)
#error "TC_SETTLE_REPLAY_PAR with slots needs the walk's slot rules (TC_S5A_WALK_SLOTS)"
#endif
TC_FN bool settle_barrier(const auth::Request& r) {
#ifdef TC_BREAK_SETTLE_REPLAY_BARRIER
  return false;  // broken build (P1): imports and slot requests admitted inside a run, their trades deferred
#endif
  if(settle::is_import(r.bytes,r.length))return true;
#if TC_WORM_GUARD
  if(worm::is_worm(r.bytes,r.length))return true;  // a worm event: alone, on rank 0 (apply_worm)
#endif
  if(r.length<104)return false;  // parse refuses it: nothing changes
  const uint32_t kind=auth::read32(r.bytes+64);
  if(kind==12u)return true;  // a bridge deposit (bridge_chain.cuh): the scalar admission, alone
#if TC_UNIFIED
  // The unified engine: kind 23 (AMBA observed) as kind 12; a MOVE (CASH op 14), whose open tag binds the slot it
  // credited once the engine applied it (auth/apply_with.cuh): the scalar admission, alone.
  if(kind==23u)return true;
  if(kind==auth::CASH&&r.length>=auth::HEADER_BYTES+2&&r.bytes[auth::HEADER_BYTES+1]==uni::OP_MOVE)return true;
#endif
  // KEY and keyed grants only change authority and receipts. The ordered
  // admission fallback still evaluates paired roots, deprecation and slot reuse.
  if(auth::grant_kind(kind)||kind==auth::KEY||kind==auth::REVOKE||kind==auth::TRADE)return false;
#if TC_COLLATERAL
#if TC_MARKET_TRANSFER
  if(auth::transfer_barrier(r.bytes,r.length))return true;
#endif
  if(kind==auth::CASH)return false;  // a deposit or withdraw: the walk's do_cash
#endif
  auth::Parsed p;
  return auth::parse(r.bytes,r.length,p);
}
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
// Diagnostic only: a history job's stages, globaltimer ns
// summed over jobs (rank 0, at the grid barriers): 0 check_history, 1 copy_state, 2 preverify,
// 3 admission and walk, 4 record, 5 kept_derive, 6 state root and events, 7 the authority's copy of
// the candidate into the tree (apply); [8] jobs, [9] events. No rule reads them.
__device__ unsigned long long tc_lat_hist[16];
TC_FN unsigned long long tc_lat_now(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ unsigned long long tc_lat_t;
TC_FN void tc_lat_mark(uint32_t stage){const auto n=tc_lat_now();tc_lat_hist[stage]+=n-tc_lat_t;tc_lat_t=n;}
#define TC_LAT_MARK(stage) do{if(!rank)tc_lat_mark(stage);}while(0)
#else
#define TC_LAT_MARK(stage) do{}while(0)
#endif
// The node's replay from `parent` into rw.candidate (the whole grid). `facts`: the window's facts
// (null: made here by preverify, as replay does). Returns APPLIED, or the first other admission.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t Tile>
static __device__ __noinline__ auth::Admission settle_walk(const auth::State<R,S,H>* parent,const auth::Genesis<R>* genesis,
    const auth::Request* events,uint32_t count,ReplayWork<R,S,H,Tile>* w,GridGroup group,const VerificationFact* facts_in,
#if TC_MAKER_SLOTS
    const uint8_t* section,uint32_t section_len,uint8_t* section_id,const uint8_t* node_slots,
#endif
    uint64_t node_time) {
  auto& c=w->candidate;auto& sr=w->srun;
  const uint32_t rank=group.rank();
  auth::copy_state(*parent,c,group);group.sync();
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  TC_LAT_MARK(1);
#endif
  if(!rank) {
    sr.begin=sr.end=sr.imports=sr.stop=0;sr.executed=0;sr.adm=auth::APPLIED;w->trade_count=0;
#if TC_MAKER_SLOTS
#if TC_NODE_TIME
    c.node_time=node_time;
#endif
    if(!section_len){section=auth::EMPTY_SECTION;section_len=2;}
    slots::section_hash(section,section_len,section_id);
    if(!consensus::equal(section_id,node_slots,32)||!auth::apply_section(c,section,section_len,w->scratch[0])){sr.adm=auth::MALFORMED;sr.stop=1;}
#endif
    sr.transcript=c.transcript;for(unsigned k=0;k<32;++k)sr.history[k]=c.history[k];
  }
  (void)node_time;
  group.sync();
  if(*reinterpret_cast<volatile uint32_t*>(&sr.stop))return sr.adm;
  const VerificationFact* facts=facts_in;
  if(!facts){preverify(c,*genesis,events,count,w->facts,w->scratch,true,group);facts=w->facts;}
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
  if(!rank)wadmit::work_reset(w->admit);
#endif
  group.sync();
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  TC_LAT_MARK(2);
#endif
  for(;;) {
    if(!rank){w->trade_count=0;sr.end=count;}
    group.sync();
    for(uint32_t j=sr.begin+rank;j<count;j+=group.size())if(settle_barrier(events[j]))atomicMin(&sr.end,j);
    group.sync();
    const uint32_t from=*reinterpret_cast<volatile uint32_t*>(&sr.begin),to=*reinterpret_cast<volatile uint32_t*>(&sr.end);
#ifdef TC_BREAK_SETTLE_REPLAY_PHASE
    // Broken build (P2): the phase rule skipped inside a run (the market taken as Open while it is admitted)
    uint8_t phase_=0;
    if(!rank){phase_=c.settle.record.phase;c.settle.record.phase=settle::PHASE_OPEN;}
    group.sync();
#endif
#if defined(TC_ADMIT_REPLAY) && TC_ADMIT_REPLAY
    // the run's admission in parallel (admit.cuh), on the candidate, to the same bytes
    wadmit::window<false>(&c,genesis,events,from,to,w->outs,w,facts,w->scratch,group);
    for(uint32_t j=from+rank;j<to;j+=group.size()){w->results[j]=w->outs[j].result;w->admissions[j]=w->outs[j].admission;}
#else
    if(!rank)for(uint32_t j=from;j<to;++j) {
      FactVerification fact{facts[j]};DeferredExecution<ReplayWork<R,S,H,Tile>> execution{*w,j};
      w->admissions[j]=auth::apply_with(c,*genesis,events[j].bytes,events[j].length,w->results[j],w->scratch[0],fact,execution);
    }
#endif
    group.sync();
#ifdef TC_BREAK_SETTLE_REPLAY_PHASE
    if(!rank)c.settle.record.phase=phase_;
#endif
    if(!rank) {
      sr.executed=c.market.executed;
      for(uint32_t j=from;j<to;++j)if(w->admissions[j]!=auth::APPLIED){sr.adm=w->admissions[j];sr.stop=1;break;}
    }
    group.sync();
    if(*reinterpret_cast<volatile uint32_t*>(&sr.stop))return sr.adm;
    const uint32_t trades=*reinterpret_cast<volatile uint32_t*>(&w->trade_count);
    if(trades) {
#if TC_UNIFIED
      const bool ok=walk_window<Tile>(c.market,w->trades,w->requests,w->positions,trades,w->walk,group,auth::unified_marks(c));
#else
      const bool ok=walk_window<Tile>(c.market,w->trades,w->requests,w->positions,trades,w->walk,group);
#endif
      for(uint32_t t=rank;t<trades;t+=group.size())w->results[w->trade_to_event[t]].trade=w->walk.outcomes[t];
      if(!rank) {
        if(!ok){sr.adm=auth::CORRUPT_STATE;sr.stop=1;}
#if TC_MAKER_SLOTS
        walk_slots_after(auth::slot_market(c),w->walk.fills,w->walk.fill_count);
#endif
        // the run's events after its last trade took their positions at admission
        c.market.executed=sr.executed;
      }
    }
    group.sync();
    if(*reinterpret_cast<volatile uint32_t*>(&sr.stop))return sr.adm;
    const uint32_t at=*reinterpret_cast<volatile uint32_t*>(&sr.end);
    if(at>=count)break;
    if(!rank) {
      // An import that is not the node's last event is a refused event (MALFORMED), named as any other refusal is, so
      // a caller that takes refused events out and walks again (core_b_exec.cuh run_exec_legacy) refuses its row as
      // exec_walk does; this walk still ends at it, as at any refusal.
      if(at+1<count&&settle::is_import(events[at].bytes,events[at].length)){w->admissions[at]=auth::MALFORMED;sr.adm=auth::MALFORMED;sr.stop=1;}
      else {
        FactVerification fact{facts[at]};auth::ScalarExecution execution;execution.kept=&c.kept;
#if TC_MAKER_SLOTS
        execution.bank_kept=&c.bank_kept;
#endif
        if(settle::is_import(events[at].bytes,events[at].length))sr.imports=1;
        w->admissions[at]=auth::apply_with(c,*genesis,events[at].bytes,events[at].length,w->results[at],w->scratch[0],fact,execution);
        if(w->admissions[at]!=auth::APPLIED){sr.adm=w->admissions[at];sr.stop=1;}
        sr.begin=at+1;
      }
    }
    group.sync();
    if(*reinterpret_cast<volatile uint32_t*>(&sr.stop))return sr.adm;
  }
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  TC_LAT_MARK(3);
#endif
  // every event recorded again, in order, from the node's starting transcript, with its real outcome
  if(!rank) {
    c.transcript=sr.transcript;for(unsigned k=0;k<32;++k)c.history[k]=sr.history[k];
    for(uint32_t i=0;i<count;++i)if(!auth::record(c,*genesis,w->results[i])){sr.adm=auth::CORRUPT_STATE;break;}
  }
  group.sync();
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  TC_LAT_MARK(4);
#endif
  if(*reinterpret_cast<volatile uint32_t*>(&sr.imports)) {
    if(!rank) {
      merkle::kept_reset(c.kept);
#if TC_MAKER_SLOTS
      slots::bank_kept_reset(c.bank_kept);
#endif
    }
  } else {
    merkle::kept_derive(parent->market,parent->kept,c.market,c.kept,group);
#if TC_MAKER_SLOTS
    if(!rank) {
      c.bank_kept=parent->bank_kept;
      for(uint32_t slot=0;slot<slots::SLOT_BANK;++slot) {
        const uint8_t* a=reinterpret_cast<const uint8_t*>(&parent->bank.slots[slot]);
        const uint8_t* b=reinterpret_cast<const uint8_t*>(&c.bank.slots[slot]);
        for(uint32_t k=0;k<sizeof(slots::SlotRecord);++k)if(a[k]!=b[k]){slots::bank_kept_mark(c.bank_kept,slot);break;}
      }
      if(slots::bank_kept_follows(c.bank_kept,parent->market))slots::bank_kept_name(c.bank_kept,c.market);
      else slots::bank_kept_reset(c.bank_kept);
    }
#endif
  }
  group.sync();
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  TC_LAT_MARK(5);
#endif
  return *reinterpret_cast<volatile auth::Admission*>(&sr.adm);
}
template<typename G> struct SettleGrid { static constexpr bool value = false; };
template<> struct SettleGrid<GridGroup> { static constexpr bool value = true; };
#endif
// Collective verification produces a private candidate. Publication belongs to
// the scalar authority owner after it checks the continuation's exact binding.
// All lanes of one block must enter this function, including all early exits.
#if TC_BOOK_ROOT_GRID
template<typename G> struct BookRootGrid { static constexpr bool value = false; };
template<> struct BookRootGrid<GridGroup> { static constexpr bool value = true; };
__device__ book::Work tc_root_book_work;  // the grid's book check of an admission's candidate (scratch)
#endif
#if TC_CORE_B
// Core B: the replayer's state root of each node it stored (the runtime's report of the client), and the order root
// over a node's events (body_leaf of each record, RFC 6962 merkle-node/v2: core_b.cuh's), made by the group.
struct CbClientRoot { uint8_t node[32], root[32]; };
__device__ CbClientRoot tc_cb_client_roots[16];
__device__ uint32_t tc_cb_client_next;
__device__ uint8_t tc_cb_leaves[TC_HISTORY][32], tc_cb_lv_a[TC_HISTORY / 2 + 1][32], tc_cb_lv_b[TC_HISTORY / 2 + 1][32];
__device__ uint32_t tc_cb_order_ok;
static __device__ __noinline__ void cb_body_leaf(const auth::Request& q, uint8_t* out) {
  const uint8_t domain[32] = "amoeba/tensor/request-body/f1"; uint8_t len4[4];
  auth::write32(len4, q.length);
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, len4, 4); sha_update(&h, q.bytes, q.length); sha_final(&h, out);
}
static __device__ __noinline__ void cb_pair(const uint8_t* l, const uint8_t* r, uint8_t* out) {
  const uint8_t domain[32] = "amoeba/tensor/merkle-node/v2";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, l, 32); sha_update(&h, r, 32); sha_final(&h, out);
}
template<typename Group> __device__ bool cb_order_root(const auth::Request* events, uint32_t n, const uint8_t want[32], Group group) {
  const uint32_t R0 = group.rank(), G = group.size();
  if (n > TC_HISTORY) return false;
  for (uint32_t i = R0; i < n; i += G) cb_body_leaf(events[i], tc_cb_leaves[i]);
  group.sync();
  uint8_t (*src)[32] = tc_cb_leaves; uint8_t (*dst)[32] = tc_cb_lv_a;
  for (uint32_t s = n; s > 1;) {
    const uint32_t next = (s + 1) >> 1;
    for (uint32_t i = R0; i < next; i += G) {
      if (2 * i + 1 < s) cb_pair(src[2 * i], src[2 * i + 1], dst[i]);
      else for (uint32_t k = 0; k < 32; ++k) dst[i][k] = src[2 * i][k];
    }
    group.sync();
    src = dst; dst = dst == tc_cb_lv_a ? tc_cb_lv_b : tc_cb_lv_a; s = next;
  }
  if (!R0) {
    uint8_t root[32];
    if (!n) { const uint8_t domain[32] = "amoeba/tensor/merkle-empty/v2"; Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_final(&h, root); }
    else for (uint32_t k = 0; k < 32; ++k) root[k] = src[0][k];
    tc_cb_order_ok = consensus::equal(root, want, 32) ? 1u : 0u;
  }
  group.sync();
  return *reinterpret_cast<volatile uint32_t*>(&tc_cb_order_ok) != 0;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t Tile,typename Group=BlockGroup>
#if TC_MAKER_SLOTS
__device__ __noinline__ consensus::HistoryResult validate(const consensus::History<R,S,H,B>& tree,
    const auth::Genesis<R>& genesis,const consensus::Node& node,const auth::Request* events,
    uint32_t count,HistoryWork<R,S,H,Tile>& work,Group group={},bool scan=false,
    const uint8_t* section=auth::EMPTY_SECTION,uint32_t section_len=2) {
#else
__device__ __noinline__ consensus::HistoryResult validate(const consensus::History<R,S,H,B>& tree,
    const auth::Genesis<R>& genesis,const consensus::Node& node,const auth::Request* events,
    uint32_t count,HistoryWork<R,S,H,Tile>& work,Group group={},bool scan=false) {
#endif
  using namespace consensus;
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  const uint32_t rank=group.rank();
  if(!rank){tc_lat_t=tc_lat_now();++tc_lat_hist[8];tc_lat_hist[9]+=count;}
#endif
  if(!group.rank()){work.status=check_history(tree,genesis,node,count,work.parent);work.hash_cycles=0;work.hashed=work.rebuilt=0;}
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  group.sync();TC_LAT_MARK(0);if(work.status!=STORED)return work.status;
#else
  group.sync();if(work.status!=STORED)return work.status;
#endif
  // Tile is a work allocation, not a new protocol/history capacity. Oversized
  // edges retain scalar GPU apply, in private scratch, without truncation.
#if defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR
  if constexpr(SettleGrid<Group>::value) {
#if TC_MAKER_SLOTS
    const bool par=count<=Tile&&tree.entries[work.parent].execution.slot_capacity>=ORDERS;  // walk.cuh rule 4
#else
    const bool par=count<=Tile;
#endif
#ifdef TC_BREAK_SETTLE_REPLAY_SCALAR
    if(false) {  // broken build control: never taken (the scalar path below)
#else
    if(par) {
#endif
#if TC_NODE_TIME
      const uint64_t nt=node.time;
#else
      const uint64_t nt=0;
#endif
#if TC_MAKER_SLOTS
      const auto r=settle_walk(&tree.entries[work.parent].execution,&genesis,events,count,&work.replay,group,nullptr,
                               section,section_len,work.section_id,node.slots,nt);
#else
      const auto r=settle_walk(&tree.entries[work.parent].execution,&genesis,events,count,&work.replay,group,nullptr,nt);
#endif
      if(!group.rank())work.replay.admission=r;
      group.sync();
      goto tc_settle_replayed;
    }
  }
#endif
#if TC_MAKER_SLOTS
  // With slots on every edge takes the scalar apply: the collective matcher
  // (market, prefix, resting_prefix, deferred matching) has no slot changes
  // yet. The node's section is applied first, from the parent's final state.
  if(true) {
    auth::copy_state(tree.entries[work.parent].execution,work.replay.candidate,group);group.sync();
    if(!group.rank()) {
      work.replay.admission=auth::APPLIED;auth::Result result;
#if TC_NODE_TIME
      work.replay.candidate.node_time=node.time;
#endif
      if(!section_len){section=auth::EMPTY_SECTION;section_len=2;}
      slots::section_hash(section,section_len,work.section_id);
      if(!equal(work.section_id,node.slots,32)||
          !auth::apply_section(work.replay.candidate,section,section_len,work.replay.scratch[0]))
        work.replay.admission=auth::MALFORMED;
      if(work.replay.admission==auth::APPLIED)
#else
#if TC_SETTLEMENT
  // With settlement on every edge takes the scalar apply too: imports and the
  // phase rule are in auth::apply_with, which the collective matcher does not run.
  if(true) {
#else
  if(count>Tile) {
#endif
    if(!group.rank()) {
      work.replay.candidate=tree.entries[work.parent].execution;
      work.replay.admission=auth::APPLIED;auth::Result result;
#endif
      for(unsigned i=0;i<count;++i) {
#if TC_SETTLEMENT
        if(i+1<count&&settle::is_import(events[i].bytes,events[i].length)){work.replay.admission=auth::MALFORMED;break;}
#endif
        work.replay.admission=auth::apply(work.replay.candidate,genesis,events[i].bytes,
          events[i].length,result,work.replay.scratch[0]);
        if(work.replay.admission!=auth::APPLIED)break;
      }
    }
    group.sync();
  } else {
    auto result=replay(tree.entries[work.parent].execution,genesis,events,count,work.replay,true,group,scan);
    if(!group.rank())work.replay.admission=result;
  }
#if defined(TC_SETTLE_REPLAY_PAR) && TC_SETTLE_REPLAY_PAR
tc_settle_replayed:
#endif
#if TC_BOOK_ROOT_GRID
  // The candidate's book structure by the whole grid (book::check: valid_book_structure's decision)
  // instead of one thread inside market_root; bound to exactly this state for the root just below.
  if constexpr(BookRootGrid<Group>::value) {
    if(work.replay.admission==auth::APPLIED) {
      if (!group.rank()) consensus::coreb::invalidate_checked_book();
      book::check(&work.replay.candidate.market,&tc_root_book_work,&merkle::tc_book_checked_ok,group);
      if(!group.rank())merkle::tc_book_checked=&work.replay.candidate.market;
      group.sync();
    }
  }
#endif
  if(!group.rank()) {
    uint64_t stamp=clock64();uint8_t id[32];auto result=work.replay.admission;
#if TC_SETTLEMENT
    if(result==auth::IMPORT_WAITING)work.status=IMPORT_WAITING;else
#endif
    if(result==auth::CAPACITY_UNAVAILABLE)work.status=HISTORY_FULL;
    else if(result!=auth::APPLIED)work.status=INVALID_HISTORY;
    else {
      work.hashed=1;
#if TC_CORE_B
      // Core B (docs/consensus.md): a node's `state` is the result digest it carries and its `history` the
      // order root (checked below on the group); the replayer keeps its own state root (tc_cb_client_roots).
      if(!auth::commitment_kept(work.replay.candidate,genesis,id,&work.rebuilt))work.status=INVALID_HISTORY;
      else{auto& k=tc_cb_client_roots[tc_cb_client_next++%16];copy32(k.node,node.id);copy32(k.root,id);}
#elif TC_FORMAT_B
      if(!auth::commitment_kept(work.replay.candidate,genesis,id,&work.rebuilt)||!equal(id,node.state,32)||
          !auth::node_events(work.replay.candidate,genesis,tree.entries[work.parent].node.position,id)||
          !equal(id,node.history,32))work.status=INVALID_HISTORY;
#else
      if(!auth::commitment_kept(work.replay.candidate,genesis,id,&work.rebuilt)||!equal(id,node.state,32)||
          !equal(work.replay.candidate.history,node.history,32))work.status=INVALID_HISTORY;
#endif
    }
    work.hash_cycles=clock64()-stamp;
#if TC_BOOK_ROOT_GRID
    merkle::tc_book_checked=nullptr;
#endif
  }
#if TC_CORE_B
  group.sync();
  if(work.status==STORED&&!cb_order_root(events,count,node.history,group))work.status=INVALID_HISTORY;
#endif
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
  group.sync();TC_LAT_MARK(6);return work.status;
#else
  group.sync();return work.status;
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t Tile,typename Group=BlockGroup>
__device__ __noinline__ consensus::HistoryResult admit(consensus::History<R,S,H,B>& tree,
    const auth::Genesis<R>& genesis,const consensus::Node& node,const auth::Request* events,
    uint32_t count,HistoryWork<R,S,H,Tile>& work,Group group={},bool scan=false) {
  auto result=validate(tree,genesis,node,events,count,work,group,scan);
  if(!group.rank()&&result==consensus::STORED) {
    auto& e=tree.entries[tree.count];e.execution=work.replay.candidate;
#if TC_FORMAT_B
#if TC_STREAM_RING
    if(!consensus::events_store(e.events,events,count))work.status=consensus::HISTORY_FULL; // the ring is full: refused (every rank reads it below)
    else{e.event_count=count;e.node=node;e.first=0;++tree.count;}
#else
    for(unsigned i=0;i<count;++i)e.events[i]=events[i];e.event_count=count;e.node=node;e.first=0;++tree.count;
#endif
    auth::set_version(e.execution,node.id,0); // a state based on this node (format B)
  }
#else
#if TC_STREAM_RING
    if(!consensus::events_store(e.events,events,count))work.status=consensus::HISTORY_FULL; // the ring is full: refused (every rank reads it below)
    else{e.event_count=count;e.node=node;e.first=0;++tree.count;}
#else
    for(unsigned i=0;i<count;++i)e.events[i]=events[i];e.event_count=count;e.node=node;e.first=0;++tree.count;
#endif
  }
#endif
#if TC_STREAM_RING
  group.sync();return work.status;
#else
  group.sync();return result;
#endif
}
} // namespace tc::parallel
