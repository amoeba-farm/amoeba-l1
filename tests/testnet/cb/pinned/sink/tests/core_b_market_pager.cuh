// Included in the live sink namespace and in its single-owner host fixture.
#pragma once
namespace cmp=tc::market_compress;
#ifndef TC_MAX_MARKETS
#define TC_MAX_MARKETS 512
#endif
#ifndef HOT_MARKET_SLOTS
#define HOT_MARKET_SLOTS 4
#endif
constexpr uint32_t MAX_MARKETS=TC_MAX_MARKETS;
static_assert(MAX_MARKETS && HOT_MARKET_SLOTS>0);
struct MarketSlot : cmp::Runtime {
  uint32_t active, market_id, resident_hot;
  bool paged;
  void* compressed_buf;
  uint64_t compressed_cap, compressed_len, last_used_seq;
  XT::State* committed_state;
#if TC_CB_TERM_EXTERNAL_API
  external_api::Outbox* api_results;
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  term_receipt_wire::Outbox* receipts;
#endif
};
__device__ MarketSlot market_slots[MAX_MARKETS];
__device__ uint32_t active_market_slot;
struct HotSlot { XT::State* state; uint32_t owner; };
__device__ HotSlot hot_slots[HOT_MARKET_SLOTS];
__device__ uint64_t page_sequence, page_evictions, page_hydrations, page_written;
__device__ cmp::Work page_work;
extern __device__ uint8_t carried_bridge_recipients[runtime::ROOTS][32];
TC_FN cmp::Keys market_keys() { return {carried_bridge_recipients}; }

TC_FN bool overlaps(const void* a,uint64_t an,const void* b,uint64_t bn) {
  if(!a || !b || !an || !bn) return false;
  uintptr_t x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
  return x<=y ? y-x<an : x-y<bn;
}
TC_FN bool storage_used(const void* p,uint64_t n) {
  if(overlaps(p,n,validator.genesis_ptr,sizeof(*validator.genesis_ptr))) return true;
  for(auto& hot:hot_slots) if(overlaps(p,n,hot.state,sizeof(XT::State))) return true;
  for(auto& m:market_slots)
    if(overlaps(p,n,m.compressed_buf,m.compressed_cap) ||
       (!m.paged && overlaps(p,n,m.committed_state,sizeof(XT::State)))) return true;
  return false;
}
TC_FN uint32_t choose_hot() {
  uint32_t best=NIL;
  for(uint32_t i=0;i<HOT_MARKET_SLOTS;++i) {
    auto& h=hot_slots[i];
    if(!h.state) continue;
    if(h.owner==NIL) return i;
    if(best==NIL || market_slots[h.owner].last_used_seq<market_slots[hot_slots[best].owner].last_used_seq) best=i;
  }
  return best;
}
TC_FN void capture_market(MarketSlot& m) {
  auto& lane=tc_cb[local.role];
  m.term=local.applied.term; m.position=local.applied.position; copy32(m.applied_id,local.applied.id);
  m.rows=local.rows; m.stream_root_known=validator.stream_root_known;
  copy32(m.stream_root,validator.stream_root);
  m.executed_position=lane.executed_position; m.queued_position=lane.queued_position;
  for(unsigned i=0;i<32;++i) m.chain_id[i]=auth::chain_named?auth::chain_named_id[i]:0;
#if TC_CB_CHAIN_RECEIPT_ROOTS
  const auto& r=tc_rolling_frontier[local.role]; m.rolling_tree=r.tree;
  m.rolling_applied=r.applied; copy32(m.rolling_anchor,r.anchor);
#endif
#if TC_CB_TERM_EXTERNAL_API
  m.api_results=api_results;
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  m.receipts=receipts;
#endif
}
TC_FN void activate_market(uint32_t slot) {
  auto& m=market_slots[slot];
  auto& lane=tc_cb[local.role];
  active_market_slot=slot; MARKET=m.market_id; live_state_bank=0;
  validator.stream_candidate_ptr=m.committed_state;
  validator.exec_authority_prefix.valid=0;
  auth::chain_name(m.chain_id);
  local.applied.term=m.term; local.applied.position=m.position; copy32(local.applied.id,m.applied_id);
  local.rows=m.rows; validator.stream_root_known=m.stream_root_known; copy32(validator.stream_root,m.stream_root);
  lane.executed_position=m.executed_position; lane.queued_position=m.queued_position;
#if TC_CB_CHAIN_RECEIPT_ROOTS
  auto& r=tc_rolling_frontier[local.role]; r.tree=m.rolling_tree;
  r.applied=m.rolling_applied; copy32(r.anchor,m.rolling_anchor);
#endif
#if TC_CB_TERM_EXTERNAL_API
  api_results=m.api_results;
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  receipts=m.receipts;
#endif
  m.last_used_seq=++page_sequence;
}
#if TC_UNIFIED
// The unified engine: no image (protocol/market_compress.cuh); nothing is saved or paged, the one engine stays resident.
template<class Group>
__device__ __noinline__ bool save_market(MarketSlot&,bool,bool,Group) { return false; }
template<class Group>
__device__ __noinline__ bool page_market(uint32_t slot,Group g,bool=false,uint32_t=NIL,const void* =nullptr,uint64_t=0) {
  (void)g;
  return local.queue && slot==active_market_slot && market_slots[slot].active;
}
#else
template<class Group>
__device__ __noinline__ bool save_market(MarketSlot& m,bool full,bool saved_keys,Group g) {
  auto* saved=saved_keys?static_cast<const cmp::Header*>(m.compressed_buf):nullptr;
  if(saved && !g.rank()) page_work.ok=cmp::validate<runtime::ROOTS,runtime::SESSIONS,TC_HISTORY>(
      saved,m.compressed_len,page_work,true) && saved->keys_only && saved->market_id==m.market_id;
  g.sync();
  if(saved && !page_work.ok) return false;
  if(!m.paged) {
    // Legacy pinned bindings have no caller-owned backing. Allocate only the
    // live key image and release it on reactivation. A failed reservation is retryable.
    const auto size=cmp::compressed_size(*m.committed_state,market_keys(),m,page_work,g,true);
    if(!size) return false;
    if(size==sizeof(cmp::Header)) {
      if(!g.rank()) m.compressed_len=0;
      g.sync(); return true;
    }
    if(!g.rank() && m.compressed_cap<size) {
      auto* ptr=malloc(size);
      if(ptr) { free(m.compressed_buf); m.compressed_buf=ptr; m.compressed_cap=size; }
    }
    g.sync();
  }
  if(!cmp::dehydrate(*m.committed_state,market_keys(),m,m.compressed_buf,m.compressed_cap,
                      &page_written,page_work,g,!full,saved)) return false;
  if(!g.rank()) m.compressed_len=page_written;
  g.sync(); return true;
}
template<class Group>
__device__ __noinline__ bool page_market(uint32_t slot,Group g,bool creating=false,uint32_t forced=NIL,
                                         const void* image=nullptr,uint64_t len=0) {
  if(!local.queue || slot>=MAX_MARKETS) return false;
  auto& next=market_slots[slot];
  if(!next.active && !creating && !image) return false;
  const uint32_t old=active_market_slot;
  if(slot==old && !image) return true;
  auto& cur=market_slots[old];
  if(!market_quiescent()) return false;
  const bool cold=!next.committed_state;
  uint32_t target=forced!=NIL?forced:(cold?choose_hot():next.resident_hot);
  if((cold || forced!=NIL) && (!next.paged || target>=HOT_MARKET_SLOTS || !hot_slots[target].state)) return false;
  const bool reassign=cold || (forced!=NIL && next.resident_hot!=forced);
  const uint32_t victim=reassign?hot_slots[target].owner:NIL;
  const bool incoming=image!=nullptr;
  if(!image && next.compressed_len) { image=next.compressed_buf; len=next.compressed_len; }
  if(image && !g.rank()) {
    page_work.ok=cmp::validate<runtime::ROOTS,runtime::SESSIONS,TC_HISTORY>(image,len,page_work,!cold && !incoming)
        && static_cast<const cmp::Header*>(image)->market_id==next.market_id;
  }
  g.sync();
  if(image && !page_work.ok) return false;
  if(cold && !creating && !image) return false;
#if TC_CB_CHECKED_BOOK_CACHE
  if (!g.rank()) invalidate_checked_book();
#endif
  if(live_state_bank) { copy_live_bank(live_committed(validator),*cur.committed_state,g); g.sync(); }
  if(!g.rank()) capture_market(cur);
  g.sync();
  if(old!=slot && !save_market(cur,victim==old,false,g)) return false;
  if(victim!=NIL && victim!=old && !save_market(market_slots[victim],true,true,g)) return false;
#if TC_WORM_VIEW
  if(!g.rank()) worm_seq_bump();
#endif
  if(!g.rank() && reassign) {
    if(!cold) hot_slots[next.resident_hot].owner=NIL;
    if(victim!=NIL) {
      market_slots[victim].committed_state=nullptr; market_slots[victim].resident_hot=NIL; ++page_evictions;
    }
    hot_slots[target].owner=slot; next.committed_state=hot_slots[target].state; next.resident_hot=target;
  }
  g.sync();
  if((cold || incoming) && image) {
    cmp::restore(*next.committed_state,market_keys(),next,image,g,&imports);
    if(!g.rank()) ++page_hydrations;
  } else cmp::load_keys<runtime::ROOTS>(market_keys(),image,g);
  if(!g.rank()) {
    next.compressed_len=0;
    if(!next.paged && next.compressed_buf) { free(next.compressed_buf); next.compressed_buf=nullptr; next.compressed_cap=0; }
    next.active=1; activate_market(slot);
    reset_market_scratch();
#if TC_WORM_VIEW
    worm_seq_bump();
#endif
  }
  g.sync(); return true;
}
#endif  // TC_UNIFIED
