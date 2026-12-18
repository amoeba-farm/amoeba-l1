#pragma once
#include "through.cuh"
// A window of trades matched in place, a run at a time. A run goes through its
// cancels (through.cuh); what the scan does not take goes one event at a time
// through tc::apply_event. Nothing here copies or validates the market per
// run: a window pays for one check of the book it starts on and one of the
// book it leaves.
namespace tc::parallel {
#if !TC_UNIFIED
// All threads of the group, 32 or more of them; ranks 0 to 31 are one warp and
// do the scanning. `m` holds the market before the window and is left holding
// it after, with the outcomes (digests included) in w.outcomes. w.reason is
// zero when the scan matched every event, and then w.fills holds every fill
// record. Positions rise and may leave gaps; they never come from completion order.
template<unsigned Tile,unsigned MaxFills,typename Group=BlockGroup>
#if TC_FORMAT_B
// Format B: `requests` (one hash an event, or null for 32 zero bytes) are what
// each event's leaf binds.
__device__ __noinline__ bool through_window(MarketState& m,const TxVector* events,const uint64_t* positions,
    unsigned count,uint64_t final_position,ScanWork<Tile,MaxFills>& w,Group group={},
    const uint8_t (*requests)[32]=nullptr) {
#else
__device__ __noinline__ bool through_window(MarketState& m,const TxVector* events,const uint64_t* positions,
    unsigned count,uint64_t final_position,ScanWork<Tile,MaxFills>& w,Group group={}) {
#endif
  static_assert(Tile<=THROUGH_LANES&&Tile>0,"one warp of events");
  static_assert(uint64_t(Tile)*UINT32_MAX*(TICKS-1)<=INT64_MAX,"window movement bound");
  if(group.size()<THROUGH_LANES||count>Tile)return false;
  auto& t=w.run;
  if(!group.rank()) {
    w.reason=0;w.metrics={};for(auto& n:w.runs)n=0;t.cut_short=0;t.begin=t.end=0;
    uint64_t previous=m.executed;
    if(final_position<m.executed)w.metrics.error=1;
    for(unsigned i=0;i<count;++i){if(positions[i]<=previous||positions[i]>final_position)w.metrics.error=1;previous=positions[i];}
    if(!w.metrics.error&&!valid_book_structure(m))w.metrics.error=1;
    if(!w.metrics.error)through_survey(m,events,count,w);
  }
  group.sync();if(w.metrics.error)return false;
#if TC_COLLATERAL
  through_bound(m,events,count,w,group);
#else
  through_bound(m,w,group);
#endif
  group.sync();
  // `begin` is every thread's own. Each takes the end of a run between two
  // barriers of its own (the last two of the loop), after rank 0 has finished
  // the run and before it can plan the next: rank 0 writes t.begin and t.end
  // again as soon as it is past the second.
  for(unsigned begin=0;begin<count;) {
    unsigned planned=0; // rank 0's: the end the plan gave this run, kept where the scan cannot write
    if(!group.rank()){through_plan(m,events,begin,count,w);planned=t.end;}
    group.sync();
    if(t.reason==SCAN&&group.rank()<THROUGH_LANES)through_scan(m,events,positions,w,group.rank());
    group.sync(); // the scan's records are complete before they are replayed
    if(!group.rank()) {
      // The scan may end its run early, at an order that would trade on
      // arrival. An end past the planned one would replay past a malformed
      // event or past the window, and an end at the beginning would never
      // finish: either refuses the scan, and tc takes the planned run.
      if(t.begin!=begin||t.end<=begin||t.end>planned){t.begin=begin;t.end=planned;if(t.reason==SCAN)t.reason=SCAN_UNSUPPORTED;}
      unsigned at=t.begin;uint32_t rested[THROUGH_LANES];
      for(auto& slot:rested)slot=NIL;
      if(t.reason==SCAN&&t.full)t.reason=SCAN_FILL_SCRATCH;
      if(t.reason==SCAN)for(;at<t.end;++at) {
        uint32_t found;
        if(!through_agrees(m,events,positions,at,w,rested,found)){t.reason=SCAN_UNSUPPORTED;break;}
        through_apply(m,events,positions,at,w,rested,found);
#if TC_FORMAT_B
        through_seal(requests?requests[at]:nullptr,events[at],at,w); // cannot refuse here: the replay has just checked the count
      }
      // What the scan did not take, one event at a time.
      for(;at<t.end;++at){m.executed=positions[at]-1;apply_event(&m,&events[at],&w.outcomes[at],nullptr,requests?requests[at]:nullptr);}
#else
        through_seal(m.digest,events[at],at,w); // cannot refuse here: the replay has just checked the count
      }
      // What the scan did not take, one event at a time.
      for(;at<t.end;++at){m.executed=positions[at]-1;apply_event(&m,&events[at],&w.outcomes[at]);}
#endif
      ++w.runs[t.reason];if(t.reason)w.reason=t.reason;
    }
    group.sync();
    begin=t.end;
    group.sync();
  }
  if(!group.rank()) {
    m.executed=final_position;
    for(unsigned i=0;i<count;++i) {
      w.metrics.fills+=w.outcomes[i].fills;w.metrics.actual_crossers+=w.outcomes[i].fills!=0;
      w.metrics.possible_crossers+=t.limits>>i&1;
    }
    w.metrics.fallback=w.reason;
    w.metrics.error=!valid_book_structure(m);
  }
  group.sync();return !w.metrics.error;
}
// The same on a private copy: `initial` is not written, the result is
// w.candidate. One copy of the market a window, none a run.
template<unsigned Tile,unsigned MaxFills,typename Group=BlockGroup>
__device__ __noinline__ bool scan_window(const MarketState& initial,const TxVector* events,
    const uint64_t* positions,unsigned count,uint64_t final_position,ScanWork<Tile,MaxFills>& w,
    unsigned rotation=0,Group group={}) {
  (void)rotation;
  if(group.size()<THROUGH_LANES||count>Tile)return false;
  copy_market(initial,w.candidate,group);
  group.sync();
  return through_window(w.candidate,events,positions,count,final_position,w,group);
}
// What a validator replaying a stored edge calls. `segments` counts the
// window's runs by how they were matched (ScanFallback).
template<unsigned Tile,unsigned MaxFills> struct SegmentedWork {
  MarketState candidate;
  ScanWork<Tile,MaxFills> scan;
  Outcome outcomes[Tile];
  // begin and end are no longer read. They stay so that this structure's size
  // differs from the one it replaced by a multiple of 16: whatever follows it
  // in a larger structure keeps its alignment (docs/building.md,
  // "A compiler hazard to know about").
  uint32_t begin,end,error,segments[6];
};
// The sizes the runtime uses, held where they were modulo 16 when the scan
// changed on 10 November: the scratch kept its remainder of 8, this structure
// its remainder of 0.
static_assert(sizeof(ScanWork<32,64>)%16==8&&sizeof(SegmentedWork<32,64>)%16==0,
  "a size that moves by 8 can misalign a copy elsewhere");
template<unsigned Tile,unsigned MaxFills,typename Group=BlockGroup>
#if TC_FORMAT_B
__device__ __noinline__ bool segmented_window(const MarketState& initial,const TxVector* events,
    const uint8_t (*requests)[32],const uint64_t* positions,unsigned count,uint64_t final_position,
#else
__device__ __noinline__ bool segmented_window(const MarketState& initial,const TxVector* events,
    const uint64_t* positions,unsigned count,uint64_t final_position,
#endif
    SegmentedWork<Tile,MaxFills>& w,Group group={}) {
  if(group.size()<THROUGH_LANES||count>Tile)return false;
  copy_market(initial,w.candidate,group);
  group.sync();
#if TC_FORMAT_B
  bool ok=through_window(w.candidate,events,positions,count,final_position,w.scan,group,requests);
#else
  bool ok=through_window(w.candidate,events,positions,count,final_position,w.scan,group);
#endif
  for(unsigned i=group.rank();i<count;i+=group.size())w.outcomes[i]=w.scan.outcomes[i];
  if(!group.rank()){w.error=!ok;for(unsigned i=0;i<6;++i)w.segments[i]=w.scan.runs[i];}
  group.sync();return ok;
}
#endif  // !TC_UNIFIED
} // namespace tc::parallel
