#pragma once
#include "history.cuh"

namespace tc::parallel {
// One GPU authority owner is suspended while its block works on a private
// candidate. Neither the peer wire format nor a host input can create a fact.
// The descriptor and candidate survive CUDA lease boundaries in device memory.
enum JobPhase : uint32_t { JOB_EMPTY, JOB_QUEUED, JOB_READY };
TC_FN bool same_node(const consensus::Node& a,const consensus::Node& b) {
  return a.market==b.market&&a.view==b.view&&a.position==b.position&&
    auth::equal(a.parent,b.parent,32)&&auth::equal(a.history,b.history,32)&&
    auth::equal(a.state,b.state,32)&&auth::equal(a.id,b.id,32);
}
#if TC_HISTORY_GRID_COPY
// The candidate already copied into the tree's next entry by the job's lanes (run, below): which
// job generation and which slot, so the authority's apply skips its own one-thread copy of the
// whole State (5.3 ms a node on an RTX 3060, sized by the State, not by the events;
// measured). Device globals: nothing in the Runtime moves.
__device__ const void* tc_hjob_copied_tree;
__device__ uint64_t tc_hjob_copied_generation;
__device__ uint32_t tc_hjob_copied_slot;
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t Tile>
struct HistoryJob {
  using Tree=consensus::History<R,S,H,B>;
  Tree* owner;
  const auth::Genesis<R>* genesis;
  consensus::Node node,parent_node;
  auth::Request events[H];
  uint8_t genesis_id[32];
  uint32_t phase,error,count,before,parent;
  uint64_t generation,completed_generation,submitted,completed,published,rejected;
  // State roots computed by replays: how many, how many hashed the whole
  // market, and the time spent in them. Diagnostic only.
  uint64_t roots,rebuilt_roots,root_cycles;
  HistoryWork<R,S,H,Tile> work;
#if TC_MAKER_SLOTS
  // The node's slot section, bound to the job as its events are.
  uint32_t section_len,section_pad[3];
  uint8_t section[(slots::SECTION_MAX_BYTES+15)/16*16];
#endif
  TC_FN void reset() {
    owner=nullptr;genesis=nullptr;phase=JOB_EMPTY;error=0;
    generation=completed_generation=submitted=completed=published=rejected=0;
    roots=rebuilt_roots=root_cycles=0;
  }
  // Called only by the authority owner, never by worker lanes. Published
  // history entries are immutable; checking their exact identity and the
  // admission frontier binds this result to that frozen parent/branch.
#if TC_MAKER_SLOTS
  TC_FN consensus::HistoryResult apply(Tree& tree,const auth::Genesis<R>& config,
      const consensus::Node& proposed,const auth::Request* requests,uint32_t size,
      const uint8_t* given=auth::EMPTY_SECTION,uint32_t given_len=2) {
    if(!given_len){given=auth::EMPTY_SECTION;given_len=2;}
    if(given_len>slots::SECTION_MAX_BYTES)return consensus::INVALID_HISTORY;
#else
  TC_FN consensus::HistoryResult apply(Tree& tree,const auth::Genesis<R>& config,
      const consensus::Node& proposed,const auth::Request* requests,uint32_t size) {
#endif
    using namespace consensus;
    if(error)return INVALID_HISTORY;
    if(phase==JOB_EMPTY) {
      uint32_t selected=B;auto status=check_history(tree,config,proposed,size,selected);
      if(status!=STORED)return status;
      if(generation==UINT64_MAX){error=1;return INVALID_HISTORY;}
      owner=&tree;genesis=&config;node=proposed;count=size;before=tree.count;
      parent=selected;
      if(parent<B)parent_node=tree.entries[parent].node;
      copy32(genesis_id,config.id);
      for(unsigned i=0;i<size;++i)events[i]=requests[i];
#if TC_MAKER_SLOTS
      section_len=given_len;for(unsigned i=0;i<given_len;++i)section[i]=given[i];
#endif
      ++generation;++submitted;phase=JOB_QUEUED;return HISTORY_PENDING;
    }
    bool bound=phase==JOB_READY&&completed_generation==generation&&owner==&tree&&
      genesis==&config&&equal(genesis_id,config.id,32)&&count==size&&before==tree.count&&
      same_node(node,proposed)&&parent==find(tree,proposed.parent);
    if(bound&&parent<B)bound=same_node(parent_node,tree.entries[parent].node);
    if(bound)for(unsigned i=0;i<count;++i) {
      if(events[i].length!=requests[i].length||events[i].length>sizeof(events[i].bytes)||
          !equal(events[i].bytes,requests[i].bytes,events[i].length)){bound=false;break;}
    }
#if TC_MAKER_SLOTS
    if(bound&&(section_len!=given_len||!equal(section,given,given_len)))bound=false;
#endif
    if(!bound){error=2;return INVALID_HISTORY;}
    auto result=work.status;
    if(result==STORED) {
      if(tree.count>=B){error=3;return INVALID_HISTORY;}
#if TC_STREAM_RING
      auto& e=tree.entries[tree.count];
      // The caller's events (bound above, byte for byte): shared when the ring holds them.
      if(!consensus::events_store(e.events,requests,count)){phase=JOB_EMPTY;return HISTORY_FULL;}
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
      const auto tc_c0=tc_lat_now();
#endif
#if TC_HISTORY_GRID_COPY
      // Copied by the lanes into exactly this entry for exactly this job: the same bytes.
      if(!(tc_hjob_copied_tree==&tree&&tc_hjob_copied_generation==completed_generation&&tc_hjob_copied_slot==tree.count))
        e.execution=work.replay.candidate;
      tc_hjob_copied_tree=nullptr;
#else
      e.execution=work.replay.candidate;
#endif
#if defined(TC_LAT_DIAG) && TC_LAT_DIAG
      tc_lat_hist[7]+=tc_lat_now()-tc_c0;
#endif
#else
      auto& e=tree.entries[tree.count];e.execution=work.replay.candidate;
      for(unsigned i=0;i<count;++i)e.events[i]=events[i];
#endif
      e.event_count=count;e.node=node;e.first=0;++tree.count;++published;
#if TC_FORMAT_B
      auth::set_version(e.execution,node.id,0); // a state based on this node, as parallel::admit (format B)
#endif
    } else if(result!=ALREADY_STORED)++rejected;
    phase=JOB_EMPTY;return result;
  }
  // A uniform dispatcher calls this with the whole block. No actor is called
  // and no packet, journal, receipt or live history is published by workers.
  template<typename Group=BlockGroup>
  __device__ __noinline__ void run(Group group={},bool scan=false) {
    if(phase!=JOB_QUEUED)return;
#if TC_MAKER_SLOTS
    validate(*owner,*genesis,node,events,count,work,group,scan,section,section_len);
#else
    validate(*owner,*genesis,node,events,count,work,group,scan);
#endif
    if(!group.rank()){roots+=work.hashed;rebuilt_roots+=work.rebuilt;root_cycles+=work.hash_cycles;}
#if TC_HISTORY_GRID_COPY
    // A stored candidate goes into the tree's next entry now, on every lane (auth::copy_state): the
    // entry beyond the tree's count is no one's until apply publishes it by counting it.
    if(!group.rank())tc_hjob_copied_tree=nullptr;
    group.sync();
    if(work.status==consensus::STORED&&owner->count<B) {
      auth::copy_state(work.replay.candidate,owner->entries[owner->count].execution,group);group.sync();
      if(!group.rank()){tc_hjob_copied_tree=owner;tc_hjob_copied_generation=generation;tc_hjob_copied_slot=owner->count;}
    }
#endif
    if(!group.rank()){completed_generation=generation;++completed;phase=JOB_READY;}
    group.sync();
  }
};
template<typename Job> struct QueuedHistoryAdmission {
  Job& job;
  template<uint32_t R,uint32_t S,uint32_t H,uint32_t B>
  TC_FN consensus::HistoryResult operator()(consensus::History<R,S,H,B>& tree,
      const auth::Genesis<R>& genesis,const consensus::Node& node,const auth::Request* events,
#if TC_MAKER_SLOTS
      uint32_t count,auth::Scratch&,const uint8_t* section=auth::EMPTY_SECTION,uint32_t section_len=2) const {
    return job.apply(tree,genesis,node,events,count,section,section_len);
  }
#else
      uint32_t count,auth::Scratch&) const { return job.apply(tree,genesis,node,events,count); }
#endif
};
} // namespace tc::parallel
