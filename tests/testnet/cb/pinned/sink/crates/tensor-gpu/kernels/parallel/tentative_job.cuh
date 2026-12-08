#pragma once
#include "history_job.cuh"
#include "prefix.cuh"
#include "request_checks.cuh"
#include "../protocol/execution.cuh"
#include "../protocol/receipts.cuh"
#if defined(TC_ENGINE) && TC_ENGINE && !TC_S5A_WALK
// The engine replaces the S5a batched walk's
// loop (parallel/walk.cuh): without the walk it would silently not run.
#error "TC_ENGINE needs TC_S5A_WALK"
#endif

namespace tc::parallel {
#if TC_WINDOW_HEAD_WARP
__device__ uint8_t tc_window_head_key[32];  // the head checked by a warp this window (window_receipt_checked)
#endif
#if TC_WINDOW_SIGN_WARP
#if !TC_SIGN_JOB || !TC_WINDOW_HEAD_WARP
#error "TC_WINDOW_SIGN_WARP needs the warp signer (TC_SIGN_JOB) and the head's warp check (TC_WINDOW_HEAD_WARP)"
#endif
__device__ uint32_t tc_wsign_len;                                   // the head's signed bytes, prepared by rank 0
__device__ crypto::ed25519::fast::WarpSignScratch tc_wsign_scratch;  // the head's signing warp (erased by it)
#endif
// Private prefix materialization from one shared execution of the ready queue.
// Matching allocation is computed once; blocks materialize and hash exact
// intermediate states without mutating the actor or changing event priority.
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
// Diagnostic only: one "TCJ" line a leader window (rank 0, globaltimer ns):
// its events, leaves, the wait from queueing to the grid taking it, and the run's stages. A global, not a member: the
// Runtime layout (and so the modules built against it) does not change.
__device__ unsigned long long tc_wdiag_queued;
TC_FN unsigned long long tc_wdiag_now(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t N> struct TentativeJob {
  using State=auth::State<R,S,H>;
  using Output=PrefixOutput<R,S,H>;
  struct Cache {
    uintptr_t owner,genesis;
    // Receipts are signed per term (format 4): the term and its base the
    // window's receipts name. `base` below is the node the stream is on.
    uint64_t term,generation,completed;
#if TC_FORMAT_B
    // Format 5: the view the leader's step head signs (receipts.cuh), and the
    // stream the window continues: the position and the kept-trees version tag
    // (auth::set_version: base node and serial) of the state it was built on,
    // then of each output consumed (bound; no state root is needed for it).
    uint64_t view,view_pad,expected_position,expected_pad;
    uint8_t expected_tag[32];
#endif
    uint32_t valid,follower,count,next,start,queue_count;
    // The pool position of each request of the window, in order. A leader's
    // window is the pooled requests it has not yet executed, from its scan
    // position on; requests that arrive later join a later window.
    uint32_t indices[H];
    // A leader's window signs ONE head over the receipts of the events it
    // executed (receipts.cuh, format 3), with the leader's hot key. Each leaf
    // is made where its event's state was materialized, side by side; one lane
    // signs the head; each receipt then takes its own path, side by side. The
    // leader sends them without signing again. Each leaf holds what the leader
    // would have stated one at a time: same view, base, result and state.
    const consensus::HotKey* key;const void* committee;uint32_t signer,signed_ok[H];
    // Which leaf each request of the window is (H for none: it did not run).
    // Sized so the structure grows by a multiple of 16 (Arrival::layout).
    uint32_t leaf_of[(H+3)/4*4],leaf_count,head_ok,leaf_pad[2];
    // The leader's shared halt word (protocol/replica.cuh, HaltShare), read
    // at the head's signing call: no fast-key signature once it is set, in
    // any market of the validator (fallback branch; 16 bytes).
    const uint32_t* stop;uint64_t stop_pad;
    consensus::TentativeReceipt receipts[H];
    uint8_t leaves[H][32];
    // Where each request of a leader's window arrived, and the leader's
    // arrival log and last signed root when the window was built
    // (protocol/arrival.cuh). Every receipt of the window signs that one head.
    consensus::Arrival arrivals[H];
    uint8_t genesis_id[32],base[32],expected[32],term_base[32];
    auth::Request requests[H];
    Output outputs[H];
#if TC_S5A_WINDOW
    // S5a: the stream's position after each output (unchanged by one not
    // APPLIED), each output's admission, and the window's end state, written once.
    alignas(16) uint64_t positions[H];
    uint32_t admissions[H];
    alignas(16) State end;
#endif
#if TC_S5B_POOL_EPOCH
    uint64_t pool_epoch,pool_epoch_pad;  // the leader's pool epoch when the window was built
#endif
#if defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE
    uint8_t tree[H][32];  // the window tree's levels above the leaves (receipts.cuh window_level)
#endif
  } caches[N];
  // Format 3 changed this cache by multiples of 16 bytes only (receipts 400
  // shorter each, leaf_of and its words 144 longer, leaves 32 a request), so
  // nothing after it moved by 8 (see Arrival::layout). Its size as a whole was
  // not a multiple of 16 before and is not asserted.
  PrefixWork<R,S,H> work;
  VerificationFact facts[H];auth::Scratch scratch[H];
  consensus::ReceiptScratch receipt_scratch[H];consensus::CryptoScratch signing[H];
  const State* parent;const auth::Genesis<R>* genesis;
  uint32_t phase,error,owner;
  uint64_t generation,submitted,completed,consumed,hits,discarded,retries;
  uint64_t windows[H+1],segments[6];
  uint64_t applications,matched,singletons;
  uint64_t resting_windows,resting_events,resting_levels;
  uint64_t roots,rebuilt_roots,root_cycles;
  unsigned long long resting_sm_mask[8];
  unsigned long long sm_mask[8];
  // The signature checks of the requests a validator's turn took in, queued
  // through this job's phase (the turn's execution slot) and run on its lanes
  // before the turn goes on: parallel/request_checks.cuh. Last, and a multiple
  // of 16 bytes, so nothing before it moved and nothing after it moved by 8.
  RequestChecks<H> checks;
  TC_FN void reset() {
    checks.reset();
    phase=JOB_EMPTY;error=owner=0;parent=nullptr;genesis=nullptr;
    generation=submitted=completed=consumed=hits=discarded=retries=0;
    applications=matched=singletons=0;roots=rebuilt_roots=root_cycles=0;
    resting_windows=resting_events=resting_levels=0;for(auto& n:resting_sm_mask)n=0;
    for(auto& c:caches)c.valid=0;
    for(auto& n:windows)n=0;for(auto& n:segments)n=0;for(auto& n:sm_mask)n=0;
  }
  TC_FN bool same_request(const auth::Request& a,const auth::Request& b) const {
    return a.length==b.length&&a.length<=sizeof(a.bytes)&&auth::equal(a.bytes,b.bytes,a.length);
  }
  // A retained nonce cannot execute again in the original admission body:
  // authentication still precedes RETRY/NONCE_CONFLICT. This only avoids
  // rematerializing an exhausted prediction window; it does not authorize an
  // unsigned retry or skip verification, and cannot invoke the market matcher.
  TC_FN bool retained_nonce(const State& state,const auth::Request& request) {
    auto& p=scratch[0].parsed;
    if(state.session_count>S||!auth::parse(request.bytes,request.length,p)||p.account>=R)return false;
    // Consecutive nonces: one below the cursor has run, whether or not its
    // result is still kept. The ordered admission body decides what to answer.
#if TC_MAKER_SLOTS
    if(!auth::session_kind(p.kind))return p.nonce<state.roots[p.account].next;
#else
    if(p.kind!=auth::TRADE)return p.nonce<state.roots[p.account].next;
#endif
    for(unsigned i=0;i<state.session_count;++i)
      if(state.sessions[i].account==p.account&&state.sessions[i].id==p.session)
        return auth::window_state(state.sessions[i].nonce,p.nonce)!=auth::NONCE_FREE;
    return false;
  }
  template<typename Actor>
  TC_FN bool bound(const Actor& a,const auth::Request& request,uint32_t index,bool follower,Cache& c) {
    if(!c.valid||c.next>=c.count||c.owner!=(uintptr_t)&a||c.genesis!=(uintptr_t)&a.genesis||
#if TC_FORMAT_B
       c.follower!=uint32_t(follower)||c.term!=a.lead_term||c.view!=a.lead_view||!auth::equal(c.term_base,a.term_base,32)||
#else
       c.follower!=uint32_t(follower)||c.term!=a.lead_term||!auth::equal(c.term_base,a.term_base,32)||
#endif
       !auth::equal(c.genesis_id,a.genesis.id,32)||!auth::equal(c.base,a.high.statement.node,32))return false;
    if(!same_request(request,c.requests[c.next]))return false;
    if(!follower) {
      // The rest of the window must still be exactly what sits at those pool
      // positions. The pool only grows between compactions, so a new arrival
      // leaves this window as it was.
      if(index!=c.indices[c.next])return false;
#if TC_S5B_POOL_EPOCH
      // S5b B: checked whole at the window's first output and after a
      // compaction; otherwise the pool only grew, and the positions still hold
      // what they held (this output's own request was compared above).
      if(c.next==0||c.pool_epoch!=a.pool_epoch) {
        for(unsigned i=c.next;i<c.count;++i)
          if(c.indices[i]>=a.request_count||!same_request(c.requests[i],a.requests[c.indices[i]]))return false;
        c.pool_epoch=a.pool_epoch;
      }
#else
      for(unsigned i=c.next;i<c.count;++i)
        if(c.indices[i]>=a.request_count||!same_request(c.requests[i],a.requests[c.indices[i]]))return false;
#endif
    }
    // The window was built on the state this actor's stream is at now.
#if TC_FORMAT_B
    // Format 5: by the stream's position and version tag, not a state root.
#if TC_S5A_WINDOW
    // S5a: the outputs consumed hold no state. a.tentative is at output `at`
    // of this window (0: the parent): the window's own pending record says
    // which (actor.cuh lazy_window), else the stream was materialized at c.next.
    // The version tag does not move inside a window (format B: apply_event
    // leaves m->digest; only set_version, at base_stream, writes it).
    uint32_t at=c.next;
    if(const auto* p=consensus::lazy_pending(a,c.requests)){if(p->taken!=c.next)return false;at=p->from;}
    const auto& now=consensus::lazy_current(a);
    return now.market.executed==(at?c.positions[at-1]:c.expected_position)&&auth::equal(now.market.digest,c.expected_tag,32);
#else
#if TC_LAZY_TENTATIVE
    const auto& now=consensus::lazy_current(a);
#else
    const auto& now=a.tentative;
#endif
    return now.market.executed==c.expected_position&&auth::equal(now.market.digest,c.expected_tag,32);
#endif
#else
    if(a.tentative_root_known)return auth::equal(a.tentative_root,c.expected,32);
    uint8_t hash[32];
    return auth::commitment(a.tentative,a.genesis,hash)&&auth::equal(hash,c.expected,32);
#endif
  }
#if TC_DIAG_FAIL_SITE
  // Diagnostic build only (hasty-crash record, 18 November): a job fault prints what
  // the window was bound to and what the actor holds now. Read-only.
  template<typename Actor>
  __device__ __noinline__ void diag(const Actor& a,const Cache& c,uint32_t code,uint32_t index,bool follower,int line) const {
#if TC_FORMAT_B
    const auto& now=consensus::lazy_current(a);
#else
    const auto& now=a.tentative;
#endif
    printf("TC_JOB_ERR %u line %d validator %u follower %u phase %u owner %u gen %llu/%llu/%llu view %llu lead_view %llu c.view %llu "
           "lead_term %llu c.term %llu c.follower %u c.valid %u next %u count %u index %u idx_next %u req_count %u tcount %u "
           "pos %llu c.pos %llu base_eq %u termbase_eq %u proposed_view %llu exec_ready %u\n",
           code,line,(unsigned)a.link.identity,(unsigned)follower,phase,owner,(unsigned long long)c.generation,(unsigned long long)c.completed,
           (unsigned long long)generation,(unsigned long long)a.replica.stable.safety.view,(unsigned long long)a.lead_view,
#if TC_FORMAT_B
           (unsigned long long)c.view,
#else
           0ull,
#endif
           (unsigned long long)a.lead_term,(unsigned long long)c.term,c.follower,c.valid,c.next,c.count,index,
           c.indices[c.next<H?c.next:0],a.request_count,a.tentative_count,(unsigned long long)now.market.executed,
#if TC_FORMAT_B
           (unsigned long long)c.expected_position,
#else
           0ull,
#endif
           (unsigned)auth::equal(c.base,a.high.statement.node,32),(unsigned)auth::equal(c.term_base,a.term_base,32),
           (unsigned long long)a.replica.stable.proposed.view,(unsigned)a.execution_ready);
  }
#define TC_JOB_ERR(k) (diag(a,c,k,index,follower,__LINE__),error=k)
#else
#define TC_JOB_ERR(k) error=k
#endif
  template<typename Actor>
  TC_FN consensus::ExecutionResult apply(Actor& a,const auth::Request& request,uint32_t index,bool follower) {
    using namespace consensus;
    if(error||a.link.identity>=N)return {false,auth::CORRUPT_STATE};
    auto& c=caches[a.link.identity];
#if TC_LAZY_TENTATIVE
    if(!follower&&phase==JOB_EMPTY&&(!c.valid||c.next==c.count))consensus::lazy_settle(a);
#endif
    if(!follower&&phase==JOB_EMPTY&&(!c.valid||c.next==c.count)&&retained_nonce(a.tentative,request)) {
      auto result=auth::apply(a.tentative,a.genesis,request.bytes,request.length,a.last_result,scratch[0]);
      if(result==auth::APPLIED){TC_JOB_ERR(8);return {false,auth::CORRUPT_STATE};}
      ++retries;++consumed;return {false,result};
    }
#if TC_LAZY_TENTATIVE && TC_S5A
    // S5a: the root is unknown after every output now, and bound reads the held
    // state in place (lazy_current): settling here would copy the whole State
    // per order (measured: the leader's execution span 10.6 -> 77 ms a decision).
#elif TC_LAZY_TENTATIVE
    if(!a.tentative_root_known)consensus::lazy_settle(a);
#endif
    bool matches=bound(a,request,index,follower,c);
    if(phase==JOB_READY) {
      if(owner!=a.link.identity||!matches||c.generation!=generation||c.completed!=generation) {
        TC_JOB_ERR(2);return {false,auth::CORRUPT_STATE};
      }
      phase=JOB_EMPTY;
    } else if(phase!=JOB_EMPTY) {TC_JOB_ERR(3);return {false,auth::CORRUPT_STATE};}
    if(matches) {
      if(c.completed!=c.generation){TC_JOB_ERR(4);return {false,auth::CORRUPT_STATE};}
      const auto& out=c.outputs[c.next];
      if(out.error){TC_JOB_ERR(5);return {false,auth::CORRUPT_STATE};}
      // out.hash is the root of out.state, hashed where it was materialized.
#if TC_S5A_WINDOW
      // S5a: no state per output. A follower's window is one request, so its
      // output's state is the window's end. The leader records how far into
      // the window its stream is (actor.cuh lazy_window_take): the end state is
      // held once the window is taken; before that the stream is re-applied
      // only if something reads it (lazy_settle).
      if(follower){consensus::follow_hold(a,c.end);a.stream_root_known=0;}
      else {
        a.receipt_signed=out.admission==auth::APPLIED&&c.signed_ok[c.next];
        if(a.receipt_signed)a.receipt=c.receipts[c.leaf_of[c.next]];
        consensus::lazy_window_take(a,c.end,c.requests,c.positions,c.admissions,c.next+1,c.count);
        a.tentative_root_known=0;
      }
      a.last_result=out.result;copy32(c.expected,out.hash);++c.next;++consumed;
#else
#if TC_S5A && TC_LAZY_TENTATIVE
      // S5a: the output's root was not computed (prefix.cuh); it is hashed where read.
      // The follower reads the output in place (actor.cuh follow_take): one State copy an order, not two.
      if(follower){consensus::follow_hold(a,out.state);a.stream_root_known=0;}
#elif TC_S5A
      // S5a: the output's root was not computed (prefix.cuh); it is hashed where read.
      if(follower){a.stream_candidate=out.state;a.stream_root_known=0;}
#else
      if(follower){a.stream_candidate=out.state;copy32(a.stream_root,out.hash);a.stream_root_known=1;}
#endif
      else {
#if TC_LAZY_TENTATIVE
#if TC_S5A
#if defined(TC_BREAK_S5A_STALE_ROOT)
        // Broken build: the root last hashed is kept as this state's (stale after any event).
        consensus::lazy_hold(a,out.state);
#else
        consensus::lazy_hold(a,out.state);a.tentative_root_known=0;
#endif
#else
        consensus::lazy_hold(a,out.state);copy32(a.tentative_root,out.hash);a.tentative_root_known=1;
#endif
#else
#if TC_S5A
        a.tentative=out.state;a.tentative_root_known=0;
#else
        a.tentative=out.state;copy32(a.tentative_root,out.hash);a.tentative_root_known=1;
#endif
#endif
        a.receipt_signed=out.admission==auth::APPLIED&&c.signed_ok[c.next];
        if(a.receipt_signed)a.receipt=c.receipts[c.leaf_of[c.next]];
      }
      a.last_result=out.result;copy32(c.expected,out.hash);++c.next;++consumed;
#if TC_FORMAT_B
      c.expected_position=out.state.market.executed;copy32(c.expected_tag,out.state.market.digest);
#endif
#endif
      if(c.next>1)++hits;
      return {false,out.admission};
    }
#if TC_LAZY_TENTATIVE
    consensus::lazy_settle(a);
#endif
    if(c.valid&&c.next<c.count)++discarded;
    if(generation==UINT64_MAX){TC_JOB_ERR(6);return {false,auth::CORRUPT_STATE};}
    c.valid=0;c.owner=(uintptr_t)&a;c.genesis=(uintptr_t)&a.genesis;
    c.term=a.lead_term;consensus::copy32(c.term_base,a.term_base);c.follower=follower;c.next=0;c.start=index;
#if TC_FORMAT_B
    c.view=a.lead_view;c.view_pad=0;
#endif
    c.queue_count=a.request_count;c.count=0;
#if TC_S5B_POOL_EPOCH
    c.pool_epoch=a.pool_epoch;
#endif
    if(follower){c.indices[0]=0;c.requests[0]=request;c.count=1;}
    // A leader's window is at most the room its stream has left (H less what
    // it holds): a window of more leaves than it takes is signed and never
    // sent, since its last leaf is never taken (measured 13 November after a
    // carried tail of 27: positions 32 to 36 had no receipt at the client).
#if defined(TC_SLOTS_WINDOW_ROOM) && TC_SLOTS_WINDOW_ROOM && TC_FORMAT_B && TC_MAKER_SLOTS
    // With format B and slots the stream holds at most H - 1 events
    // (execution_step: the node's placement point takes one of its H positions), so a window is at
    // most H - 1 - tentative_count leaves; one more is signed and never sent (its last leaf never runs:
    // a new leader's first node after a takeover, whose pass is a full backlog).
#ifdef TC_BREAK_SLOTS_WINDOW_ROOM
    else for(unsigned i=index;i<a.request_count&&c.count<H-a.tentative_count;++i) {  // broken build: the old room
#else
    else for(unsigned i=index;i<a.request_count&&c.count<H-1-a.tentative_count;++i) {
#endif
#else
    else for(unsigned i=index;i<a.request_count&&c.count<H-a.tentative_count;++i) {
#endif
#if TC_S5B
      if(pool_executed(a,i))continue;
#else
      if(i<64&&((a.executed_mask>>i)&1))continue;
#endif
      if(c.count){c.arrivals[c.count]=c.arrivals[0];c.arrivals[c.count].number=a.arrivals.held[i].number;c.arrivals[c.count].slot=a.arrivals.held[i].slot;}
      else consensus::arrival_statement(a,i,c.arrivals[0]);
      c.indices[c.count]=i;c.requests[c.count++]=a.requests[i];
    }
    if(!c.count||c.count>H||(!follower&&c.indices[0]!=index)){TC_JOB_ERR(7);return {false,auth::CORRUPT_STATE};}
#if TC_FORMAT_B
    c.expected_position=a.tentative.market.executed;c.expected_pad=0;copy32(c.expected_tag,a.tentative.market.digest);
#else
    if(a.tentative_root_known)copy32(c.expected,a.tentative_root);
    else if(!auth::commitment_kept(a.tentative,a.genesis,c.expected)){TC_JOB_ERR(7);return {false,auth::CORRUPT_STATE};}
#endif
    copy32(c.genesis_id,a.genesis.id);copy32(c.base,a.high.statement.node);
    c.key=follower?nullptr:&a.hot;c.committee=&a.committee;c.signer=a.link.identity;
#if TC_BATCH_RECEIPTS
    if(!follower)consensus::batch::tc_rcpt_base[a.link.identity&(consensus::batch::IDS-1)]=a.tentative_count;  // S4: this window's first leaf position
#endif
#if TC_BATCH_EXEC
    if(!follower){const uint32_t who=a.link.identity&(consensus::batch::IDS-1);
      consensus::batch::tc_exec_events[who]=a.tentative_events+a.tentative_count;consensus::batch::tc_exec_all[who]=0;}  // S5: where the job writes the events
#endif
    c.stop=a.share?&a.share->stop:nullptr;c.stop_pad=0;
    for(unsigned i=0;i<H;++i)c.signed_ok[i]=0;
    parent=&a.tentative;genesis=&a.genesis;owner=a.link.identity;
    c.generation=++generation;c.completed=0;++submitted;++windows[c.count];phase=JOB_QUEUED;
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
    tc_wdiag_queued=tc_wdiag_now();
#endif
    return {true,auth::APPLIED};
  }
#undef TC_JOB_ERR
#if TC_BATCH_EXEC
  // S5: the leader takes a ready window whole when the grid found every
  // one of its events applied (no import) and wrote them into the stream (tc_exec_*): what taking it output by
  // output does (apply, actor.cuh execution_step), O(1) on the lane but the pool marks. Else: false, the usual path.
  template<typename Actor>
  __device__ __noinline__ bool take_window(Actor& a,uint32_t index) {
    using namespace consensus;
    if(error||a.link.identity>=N)return false;
    const uint32_t who=a.link.identity&(batch::IDS-1);auto& c=caches[a.link.identity];
    if(phase==JOB_READY){if(owner!=a.link.identity||c.generation!=generation)return false;}
    else if(phase!=JOB_EMPTY)return false;
    if(!c.valid||c.completed!=c.generation||c.follower||c.next!=0||!c.count||!batch::tc_exec_all[who]||batch::tc_exec_gen[who]!=c.generation)return false;
    if(index>=a.request_count||a.tentative_count+c.count>H||!bound(a,a.requests[index],index,false,c))return false;
    const uint32_t n=c.count;
    if(phase==JOB_READY)phase=JOB_EMPTY;
#if TC_BATCH_WIRE
    // S3: each taken event's arrival number (the leader's plan finds whole batches by them), in the loop that marks the pool.
    for(uint32_t i=0;i<n;++i){pool_mark(a,c.indices[i]);batch::wire_num(a,a.tentative_count+i,a.arrivals.held[c.indices[i]].number);}
#else
    for(uint32_t i=0;i<n;++i)pool_mark(a,c.indices[i]);
#endif
    a.tentative_count+=n;
    lazy_window_take(a,c.end,c.requests,c.positions,c.admissions,n,n);
    a.tentative_root_known=0;a.receipt_signed=0;a.last_result=c.outputs[n-1].result;copy32(c.expected,c.outputs[n-1].hash);
    c.next=n;consumed+=n;hits+=n-1;
    a.request_scan=c.indices[n-1]+1;a.pass_progress=1;a.window_ready=0;
    ++batch::tc_exec_counts[who][0];batch::tc_exec_counts[who][1]+=n;
    {  // the grid-made body leaves now cover [0, valid) of this stream if the window continues them
      const uint32_t base=a.tentative_count-n;
      if(batch::tc_exec_serial[who]!=a.tentative_serial){batch::tc_exec_serial[who]=a.tentative_serial;batch::tc_exec_valid[who]=base?0u:n;}
      else if(batch::tc_exec_valid[who]==base)batch::tc_exec_valid[who]=base+n;
      else if(batch::tc_exec_valid[who]>base)batch::tc_exec_valid[who]=base;
    }
    return true;
  }
#endif
#if TC_S5A_WINDOW
  // tentative_leaf (receipts.cuh, format 5) for the event at `position` of a
  // later state that still keeps its receipt: the same fields, read from there.
  static __device__ __noinline__ bool leaf_at(const State& end,uint64_t position,const consensus::Arrival& arrival,
                                              consensus::TentativeReceipt& receipt) {
    auto kept=auth::receipt_at(end,position);
    if(!kept)return false;
    receipt.market=end.market.market;
    receipt.arrival.number=arrival.number;receipt.arrival.slot=arrival.slot;
    receipt.result=kept->result;consensus::copy32(receipt.request,kept->request);
#if TC_FORMAT_B && defined(TC_RECEIPT_COUNTERS)
    // TEST ONLY (merged tree, docs/state-commitments.md): the lying leader's
    // runtime mutant bits of receipts.cuh tentative_leaf, here too: with
    // TC_S5A_WINDOW the window's receipts come from this function, not from there.
    if((consensus::tc_receipt_mutant&1)&&receipt.result.trade.fills) {
      receipt.result.history[0]^=1;receipt.result.trade.digest[0]^=1;
#if TC_LYING_PROOF
      consensus::tc_receipt_lied[receipt.result.position%4096]=receipt.result.position<<8|1;
#endif
    }
#if TC_LYING_PROOF
    if((consensus::tc_receipt_mutant&16)&&receipt.result.kind==auth::TRADE&&!receipt.result.trade.fills) {
      receipt.result.trade.rested+=1;
      if(!merkle::b::event_leaf(receipt.request,nullptr,0,&receipt.result.trade,merkle::b::RUNTIME_LEAF,
                                receipt.result.trade.digest))return false;
      consensus::copy32(receipt.result.history,receipt.result.trade.digest);
      consensus::tc_receipt_lied[receipt.result.position%4096]=receipt.result.position<<8|1;
    }
#endif
#endif
    return true;
  }
#endif
  __device__ __noinline__ void run(GridGroup grid) {
    if(phase!=JOB_QUEUED)return;
    // A turn's request checks, not a window: their answers go to the owner
    // (checks.phase READY); this job is free again for the window that follows.
    if(checks.phase==JOB_QUEUED) {
      checks.run(grid);
      if(!grid.rank())phase=JOB_EMPTY;
      grid.sync();return;
    }
    auto& c=caches[owner];
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
    unsigned long long wd[6]={0,0,0,0,0,0};if(!grid.rank())wd[0]=tc_wdiag_now();
#define TC_WD(k) do{grid.sync();if(!grid.rank())wd[k]=tc_wdiag_now();}while(0)
#endif
    preverify(*parent,*genesis,c.requests,c.count,facts,scratch,true,grid);
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
    TC_WD(1);
#endif
#if TC_S5A_WINDOW
    execute_prefixes(*parent,*genesis,c.requests,c.count,c.outputs,work,facts,scratch,grid,c.end);
    if(!grid.rank()) {
      // The stream's position after each output: an event not APPLIED leaves it.
      uint64_t at=parent->market.executed;
      for(unsigned i=0;i<c.count;++i) {
        const auto& out=c.outputs[i];
        if(!out.error&&out.admission==auth::APPLIED)at=out.result.position;
        c.positions[i]=at;c.admissions[i]=out.admission;
      }
    }
    grid.sync();
#else
    execute_prefixes(*parent,*genesis,c.requests,c.count,c.outputs,work,facts,scratch,grid);
#endif
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
    TC_WD(2);
#endif
    if(c.key) {
      const auto& committee=*(const consensus::Committee<N>*)c.committee;
      // Leaf k is the k-th event of the window that executed, in order. One GPU
      // thread a leaf, spread over the blocks.
      for(unsigned i=grid.task_rank();i<c.count;i+=grid.size()) {
        auto& out=c.outputs[i];
        c.leaf_of[i]=H;
        if(out.error||out.admission!=auth::APPLIED)continue;
        uint32_t k=0;for(unsigned j=0;j<i;++j)if(!c.outputs[j].error&&c.outputs[j].admission==auth::APPLIED)++k;
        c.leaf_of[i]=k;c.receipts[k]={};
#if TC_S5A_WINDOW
        // S5a: the leaf from the window's end state, which keeps every receipt of the window.
        c.signed_ok[i]=leaf_at(c.end,out.result.position,c.arrivals[i],c.receipts[k]);
#else
        c.signed_ok[i]=consensus::tentative_leaf(*genesis,out.state,c.arrivals[i],c.receipts[k],out.hash);
#endif
      }
      grid.sync();
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
      TC_WD(3);
#endif
#if defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE
      // The leaves hashed side by side, the window's tree built once
      // (level by level), the head signed from it on one lane, each receipt's path read from it.
      if(!grid.rank()) {
        uint32_t n=0;bool ok=true;
        for(unsigned i=0;i<c.count;++i)if(c.leaf_of[i]<H){++n;ok=ok&&c.signed_ok[i];}
        c.leaf_count=n;c.head_ok=ok;c.leaf_pad[0]=0;
      }
      grid.sync();
      for(unsigned k=grid.task_rank();k<c.leaf_count;k+=grid.size())
        if(!consensus::receipt_leaf(c.receipts[k],receipt_scratch[k],c.leaves[k]))atomicOr(&c.leaf_pad[0],1u);
      grid.sync();
#if TC_BATCH_RECEIPTS
      // S4: each leaf at its stream position for the node's one tree
      // (batch::receipts_queue at the proposal); no window head is signed, no window path made.
      {
        const uint32_t who=c.signer&(consensus::batch::IDS-1),base=consensus::batch::tc_rcpt_base[who];
        for(unsigned k=grid.task_rank();k<c.leaf_count;k+=grid.size())
          if(base+k<consensus::batch::RCPT_MAX)for(unsigned b=0;b<32;++b)consensus::batch::tc_rcpt_leaves[who][base+k][b]=c.leaves[k][b];
        if(c.leaf_pad[0])atomicOr(&consensus::batch::tc_batch_error,32ull);
        grid.sync();
        if(!grid.rank())c.head_ok=0;
        grid.sync();
      }
#endif
#if TC_BATCH_EXEC
      // S5: the window's verdict (every event applied, none an import) and its events into the stream, side by side.
      {
        const uint32_t who=c.signer&(consensus::batch::IDS-1);
        if(!grid.rank()){
          bool all=c.leaf_count==c.count;
#if TC_SETTLEMENT
          for(unsigned i=0;i<c.count&&all;++i)all=!settle::is_import(c.requests[i].bytes,c.requests[i].length);
#endif
          consensus::batch::tc_exec_all[who]=all;consensus::batch::tc_exec_gen[who]=c.generation;
        }
        auth::Request* out=consensus::batch::tc_exec_events[who];const uint32_t lb=consensus::batch::tc_rcpt_base[who];
        for(unsigned i=grid.task_rank();i<c.count;i+=grid.size())if(out&&c.leaf_of[i]<H){
          out[c.leaf_of[i]]=c.requests[i];
          // and its proposal body leaf (request_leaf), for the proposal's fragments (actor.cuh drive)
          if(lb+c.leaf_of[i]<consensus::batch::MAX){uint8_t len4[4];consensus::request_leaf(c.requests[i],len4,consensus::batch::tc_exec_leaves[who][lb+c.leaf_of[i]]);}
        }
        grid.sync();
      }
#endif
      for(unsigned j=1;(c.leaf_count>>j)!=0;++j) {
        consensus::window_level(c.leaves,c.tree,c.leaf_count,j,grid.task_rank(),grid.size());
        grid.sync();
      }
      if(!grid.rank()) {
        const uint32_t n=c.leaf_count;const bool ok=c.head_ok!=0;
#if TC_WINDOW_SIGN_WARP
        // The head over the built tree prepared here, signed below by a warp (latency branch).
        tc_wsign_len=n&&ok&&!consensus::word_set(c.stop)?consensus::sign_window_built_prepare<N>(genesis->id,c.term,c.term_base,c.signer,c.arrivals[0],
                                               c.receipts,n,c.leaves,c.tree,c.leaf_pad[0]==0,receipt_scratch[0],c.view):0u;
        c.head_ok=tc_wsign_len!=0;
#else
        c.head_ok=n&&ok&&!consensus::word_set(c.stop)&&consensus::sign_window_built(genesis->id,committee,c.term,c.term_base,c.signer,*c.key,c.arrivals[0],
                                               c.receipts,n,c.leaves,c.tree,c.leaf_pad[0]==0,receipt_scratch[0],c.view);
#endif
#if TC_S5B && TC_S5A_WINDOW
        if(c.head_ok){++consensus::s5b_heads[0];if(n>consensus::s5b_heads[4])consensus::s5b_heads[4]=n;}
        else if(n){
          ++consensus::s5b_heads[!ok?1:consensus::word_set(c.stop)?3:2];
          if(n>consensus::s5b_heads[5])consensus::s5b_heads[5]=n;consensus::s5b_heads[6]=c.count;
        }
#endif
      }
      grid.sync();
#if TC_WINDOW_SIGN_WARP
      // The latency work's warp signing of the head, here over the built tree's head.
      if(c.head_ok&&grid.rank()<32) {
        const uint32_t length=tc_wsign_len,signer=c.signer;auto& hs=receipt_scratch[0];int go=0;
#if TC_NODISK
        // The key in force at the window's view (docs/keys-and-identity.md).
        if(!grid.rank())go=signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS,c.view)&&
                          auth::equal(c.key->public_key,consensus::hot_key_at(committee,signer,c.view),32)&&
                          consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length);
#else
        if(!grid.rank())go=signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS)&&
                          auth::equal(c.key->public_key,committee.hot[signer],32)&&
                          consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length);
#endif
        go=__shfl_sync(0xffffffffu,go,0);__syncwarp();
        if(go)crypto::ed25519::fast::sign_expanded_warp(c.key->secret,c.key->public_key,hs.message,length,c.receipts[0].signature,tc_wsign_scratch);
        if(!grid.rank()&&!go)c.head_ok=0;
      }
      grid.sync();
#endif
#if TC_WINDOW_HEAD_WARP
      // The latency work's warp check of the fresh head (the one over the built tree),
      // before any receipt is released; each leaf then checks its path from the same tree against it.
      if(c.head_ok&&grid.rank()<32) {
        auto& hs=receipt_scratch[0];const uint32_t signer=c.signer;bool ok=false;uint32_t length=0;
        if(!grid.rank())length=consensus::tentative_signed_bytes(hs,committee.genesis,c.receipts[0]);
        length=__shfl_sync(0xffffffffu,length,0);__syncwarp();
#if TC_NODISK
        if(length&&signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS,c.view)&&
           consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length)) {
          const auto* table=consensus::hot_table_for(committee,signer,c.view);
          if(table)
            ok=crypto::ed25519::fast::verify_prepared_warp<2>(consensus::hot_key_at(committee,signer,c.view),32,*table,
                                                              hs.message,length,c.receipts[0].signature,64,signing[0].ed);
          else {  // a key admitted later whose table is not built yet (section 18): lane 0, the scalar verifier
            if(!grid.rank())ok=crypto::ed25519::verify_valid_key(consensus::hot_key_at(committee,signer,c.view),32,hs.message,length,
                                                                 c.receipts[0].signature,64,signing[0].ed);
            ok=__shfl_sync(0xffffffffu,ok?1:0,0)!=0;
          }
        }
#else
        if(length&&signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS)&&
           consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length))
          ok=crypto::ed25519::fast::verify_prepared_warp<2>(committee.hot[signer],32,committee.hot_tables[signer],hs.message,length,
                                                            c.receipts[0].signature,64,signing[0].ed);
#endif
        if(!grid.rank()){
          if(ok)consensus::receipt_head_key(committee,signer,hs.message,length,c.receipts[0].signature,tc_window_head_key TC_ND_VIEW(c.view));
          else c.head_ok=0;
        }
      }
      grid.sync();
#endif
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
      TC_WD(4);
#endif
      for(unsigned i=grid.task_rank();i<c.count;i+=grid.size()) {
        if(c.leaf_of[i]>=H)continue;
#if TC_WINDOW_HEAD_WARP
        c.signed_ok[i]=c.head_ok&&consensus::window_receipt_built_checked(committee,c.receipts,c.leaf_count,c.leaf_of[i],
                                                                         c.leaves,c.tree,receipt_scratch[i],signing[i],tc_window_head_key);
#else
        c.signed_ok[i]=c.head_ok&&consensus::window_receipt_built(committee,c.receipts,c.leaf_count,c.leaf_of[i],
                                                                 c.leaves,c.tree,receipt_scratch[i],signing[i]);
#endif
#if TC_S5B && TC_S5A_WINDOW
        if(c.head_ok){
          if(c.signed_ok[i])atomicAdd(&consensus::s5b_heads[10],1ull);
          else{atomicAdd(&consensus::s5b_heads[7],1ull);
               atomicMax(&consensus::s5b_heads[9],(unsigned long long)c.leaf_of[i]);
               atomicMax(&consensus::s5b_heads[8],0xffffull-c.leaf_of[i]);}
        }
#endif
      }
#else
      // One head for the window: the arrival log as it stood when the window
      // was built, and the root the leader signed before it.
      if(!grid.rank()) {
        uint32_t n=0;bool ok=true;
        for(unsigned i=0;i<c.count;++i)if(c.leaf_of[i]<H){++n;ok=ok&&c.signed_ok[i];}
        c.leaf_count=n;
#if TC_WINDOW_SIGN_WARP
        // The head prepared here; signed below by a warp (the window's signing, as a vote's).
        tc_wsign_len=n&&ok&&!consensus::word_set(c.stop)?consensus::sign_window_prepare<N>(genesis->id,c.term,c.term_base,c.signer,c.arrivals[0],
#if TC_FORMAT_B
                                               c.receipts,n,c.leaves,receipt_scratch[0],c.view):0u;
#else
                                               c.receipts,n,c.leaves,receipt_scratch[0]):0u;
#endif
        c.head_ok=tc_wsign_len!=0;
#else
        c.head_ok=n&&ok&&!consensus::word_set(c.stop)&&consensus::sign_window(genesis->id,committee,c.term,c.term_base,c.signer,*c.key,c.arrivals[0],
#if TC_FORMAT_B
                                               c.receipts,n,c.leaves,receipt_scratch[0],c.view);
#else
                                               c.receipts,n,c.leaves,receipt_scratch[0]);
#endif
#endif
#if TC_S5B && TC_S5A_WINDOW
        if(c.head_ok){++consensus::s5b_heads[0];if(n>consensus::s5b_heads[4])consensus::s5b_heads[4]=n;}
        else if(n){
          ++consensus::s5b_heads[!ok?1:consensus::word_set(c.stop)?3:2];
          if(n>consensus::s5b_heads[5])consensus::s5b_heads[5]=n;consensus::s5b_heads[6]=c.count;
        }
#endif
      }
      grid.sync();
#if TC_WINDOW_SIGN_WARP
      // The head's signature by one warp (fast::sign_expanded_warp: sign_expanded's bytes), with
      // hot_sign's own tests first; the check below (TC_WINDOW_HEAD_WARP) follows before any release.
      if(c.head_ok&&grid.rank()<32) {
        const uint32_t length=tc_wsign_len,signer=c.signer;auto& hs=receipt_scratch[0];int go=0;
#if TC_NODISK
        // The key in force at the window's view (docs/keys-and-identity.md).
        if(!grid.rank())go=signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS,c.view)&&
                          auth::equal(c.key->public_key,consensus::hot_key_at(committee,signer,c.view),32)&&
                          consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length);
#else
        if(!grid.rank())go=signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS)&&
                          auth::equal(c.key->public_key,committee.hot[signer],32)&&
                          consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length);
#endif
        go=__shfl_sync(0xffffffffu,go,0);__syncwarp();
        if(go)crypto::ed25519::fast::sign_expanded_warp(c.key->secret,c.key->public_key,hs.message,length,c.receipts[0].signature,tc_wsign_scratch);
        if(!grid.rank()&&!go)c.head_ok=0;
      }
      grid.sync();
#endif
#if TC_WINDOW_HEAD_WARP
      // The leader's own fresh head signature, checked once, by one warp, before any receipt is
      // released (the guard each leaf's check gave, verify_valid_key on a lane each: the same
      // decision as verify_prepared_warp on the hot key's table); then each leaf's other checks.
      if(c.head_ok&&grid.rank()<32) {
        auto& hs=receipt_scratch[0];const uint32_t signer=c.signer;bool ok=false;uint32_t length=0;
        if(!grid.rank())length=consensus::tentative_signed_bytes(hs,committee.genesis,c.receipts[0]);
        length=__shfl_sync(0xffffffffu,length,0);__syncwarp();  // lane 0 wrote the head's bytes
#if TC_NODISK
        if(length&&signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS,c.view)&&
           consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length)) {
          const auto* table=consensus::hot_table_for(committee,signer,c.view);
          if(table)
            ok=crypto::ed25519::fast::verify_prepared_warp<2>(consensus::hot_key_at(committee,signer,c.view),32,*table,
                                                              hs.message,length,c.receipts[0].signature,64,signing[0].ed);
          else {  // a key admitted later whose table is not built yet (section 18): lane 0, the scalar verifier
            if(!grid.rank())ok=crypto::ed25519::verify_valid_key(consensus::hot_key_at(committee,signer,c.view),32,hs.message,length,
                                                                 c.receipts[0].signature,64,signing[0].ed);
            ok=__shfl_sync(0xffffffffu,ok?1:0,0)!=0;
          }
        }
#else
        if(length&&signer<N&&consensus::hot_granted(committee,signer,consensus::HOT_RECEIPTS)&&
           consensus::hot_permits(consensus::HOT_RECEIPTS,hs.message,length))
          ok=crypto::ed25519::fast::verify_prepared_warp<2>(committee.hot[signer],32,committee.hot_tables[signer],hs.message,length,
                                                            c.receipts[0].signature,64,signing[0].ed);
#endif
        if(!grid.rank()){
          if(ok)consensus::receipt_head_key(committee,signer,hs.message,length,c.receipts[0].signature,tc_window_head_key TC_ND_VIEW(c.view));
          else c.head_ok=0;
        }
      }
      grid.sync();
#endif
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
      TC_WD(4);
#endif
      for(unsigned i=grid.task_rank();i<c.count;i+=grid.size()) {
        if(c.leaf_of[i]>=H)continue;
#if TC_WINDOW_HEAD_WARP
        c.signed_ok[i]=c.head_ok&&consensus::window_receipt_checked(committee,c.receipts,c.leaf_count,c.leaf_of[i],
                                                             c.leaves,receipt_scratch[i],signing[i],tc_window_head_key);
#else
        c.signed_ok[i]=c.head_ok&&consensus::window_receipt(committee,c.receipts,c.leaf_count,c.leaf_of[i],
                                                             c.leaves,receipt_scratch[i],signing[i]);
#endif
#if TC_S5B && TC_S5A_WINDOW
        if(c.head_ok){
          if(c.signed_ok[i])atomicAdd(&consensus::s5b_heads[10],1ull);
          else{atomicAdd(&consensus::s5b_heads[7],1ull);
#if TC_FORMAT_B && !TC_SETTLEMENT && !TC_MAKER_SLOTS
               {const uint32_t why=consensus::receipt_path(c.leaves,c.leaf_count,c.leaf_of[i],c.receipts[c.leaf_of[i]].path,c.receipts[c.leaf_of[i]].path_count)?
                  consensus::s5b_receipt_reason(committee,c.receipts[c.leaf_of[i]].market,c.receipts[c.leaf_of[i]],receipt_scratch[i]):12;
                atomicOr(&consensus::s5b_heads[12],1ull<<why);}
#endif
               atomicMax(&consensus::s5b_heads[9],(unsigned long long)c.leaf_of[i]);
               atomicMax(&consensus::s5b_heads[8],0xffffull-c.leaf_of[i]);}
        }
#endif
      }
#endif
      grid.sync();
    }
    if(!threadIdx.x&&blockIdx.x<c.count) {
      auto sm=sm_id();if(sm<512)atomicOr(sm_mask+sm/64,1ull<<(sm%64));
    }
    grid.sync();
    if(!grid.rank()) {
      for(unsigned i=0;i<6;++i)segments[i]+=work.segments[i];
      applications+=work.applications;matched+=work.matched;singletons+=work.singletons;
      roots+=work.roots;rebuilt_roots+=work.rebuilt_roots;root_cycles+=work.root_cycles;
      resting_windows+=work.resting_windows;resting_events+=work.resting_events;resting_levels+=work.resting_levels;
      for(unsigned i=0;i<8;++i)resting_sm_mask[i]|=work.resting_sm_mask[i];
      c.completed=c.generation;c.valid=1;++completed;phase=JOB_READY;
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
      // pre: preverify; exec: execute_prefixes (admission, walk / engine, records, end); leaf: the leaves;
      // head: the window's head signed (one thread); rcpt: the receipts (or 0 for a follower's check).
      if(c.key){const unsigned long long t=tc_wdiag_now();
        printf("TCJ owner=%u events=%u leaves=%u wait=%llu pre=%llu exec=%llu leaf=%llu head=%llu rcpt=%llu total=%llu\n",(unsigned)c.signer,
               c.count,c.leaf_count,wd[0]-tc_wdiag_queued,wd[1]-wd[0],wd[2]-wd[1],wd[3]-wd[2],wd[4]-wd[3],t-wd[4],t-wd[0]);}
#endif
    }
    grid.sync();
  }
#if defined(TC_WINDOW_DIAG) && TC_WINDOW_DIAG
#undef TC_WD
#endif
};
template<typename Job> struct QueuedTentativeExecution {
  Job& job;
  // Pool intake is batched (protocol/actor.cuh, intake_request): the requests
  // a turn takes in are checked on the lanes, then pooled in arrival order.
  // Test builds only: -DTC_SCALAR_INTAKE pools on arrival with the scalar
  // check, as before fix B, to measure the window fill (fix A) alone.
#ifdef TC_SCALAR_INTAKE
  static constexpr bool BATCHED_INTAKE=false;
#else
  static constexpr bool BATCHED_INTAKE=true;
#endif
  TC_FN auto& checks() const { return job.checks; }
#if TC_BATCH_EXEC
  static constexpr bool WINDOW_TAKE=true;
  template<typename Actor> TC_FN bool take(Actor& a,uint32_t index) const { return job.take_window(a,index); }
#endif
  // The checks are queued through the execution job's own phase, so that the
  // turn waits for them as for a window (the runtime runs this job, then the
  // same drive again). Only from an idle job: anything else is a fault.
  TC_FN bool queue_checks() const {
    if(job.phase!=JOB_EMPTY||job.error){job.error=job.error?job.error:9;return false;}
    job.checks.phase=JOB_QUEUED;job.phase=JOB_QUEUED;return true;
  }
  template<typename Actor>
  TC_FN consensus::ExecutionResult operator()(Actor& a,const auth::Request& r,uint32_t i,bool follower) const {
    return job.apply(a,r,i,follower);
  }
};
// Whether a grid job is queued on this execution (the turn runs it, then the
// caller again): a held window.
template<typename Job> TC_FN bool execution_queued(const QueuedTentativeExecution<Job>& e) { return e.job.phase==JOB_QUEUED; }
} // namespace tc::parallel
