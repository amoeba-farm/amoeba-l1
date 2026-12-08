// Included in funded. The follower's assembly extent remains provisional until
// its signed order root and canonical native body independently verify.
namespace mixed_extent {
constexpr uint32_t KIND=6;
__device__ bool enabled,queued;
struct RangeStats {
  uint64_t mask,accepted_at,first_sent,last_sent;
  uint32_t word,packets,bytes,last_index_plus_one;
  // Only the detached worker writes these fields, immediately before its own reset.
  uint32_t rewinds,last_rewind_from;
  uint64_t completed_replay_bytes;
};
__device__ RangeArray<RangeStats[N]> by_range;
__device__ RangeArray<uint64_t> attempted;
__device__ uint64_t hints,requested_fragments,accepted,accepted_fragments,full_fallbacks,ignored;

TC_FN bool backstop(uint32_t k,uint64_t now) {
  const uint64_t at=attempted[k];
  return enabled && at && at!=UINT64_MAX && now-at>=RETRY_NS/8;
}

TC_FN bool same_assembly(uint32_t k,const batch::Entry& e) {
  return !e.source && e.generation && e.total>batch::BODY_HEAD && e.total<=arrival::byte_caps[k] &&
         equal(e.id,body_id(k),32);
}
TC_FN const batch::Entry* observed(uint32_t k) {
  if (!enabled || !arrival::mixed(k) || !arrival::known(k)) return nullptr;
  for (uint32_t slot=0; slot<batch::WIRE_SLOTS_; ++slot) {
    const auto& e=batch::tc_wire[live.who][slot];
    if ((e.state==batch::W_PART || e.state==batch::W_DONE) && same_assembly(k,e)) return &e;
  }
  return nullptr;
}

TC_FN bool request(uint32_t k,uint64_t now) {
  const uint8_t one=0;
  if (!enabled || !arrival::mixed(k) || !live.got[k] || !arrival::known(k))
    return emit(0,&one,1,body_id(k),0,true);
  const uint64_t at=attempted[k];
  if (at && at!=UINT64_MAX && !backstop(k,now)) return false;
  if (!at) {
    for (uint32_t slot=0; slot<batch::WIRE_SLOTS_; ++slot) {
      const auto& entry=batch::tc_wire[live.who][slot];
      if (entry.state!=batch::W_PART || !same_assembly(k,entry)) continue;
      const uint32_t frames=transport::count(entry.total);
      if (!entry.received || entry.received>=frames || frames-entry.received>64) continue;
      uint32_t word; uint64_t mask;
      if (!first_missing_word(entry.present,frames,word,mask) ||
          uint32_t(__popcll(mask))!=frames-entry.received) continue;
      uint8_t payload[20];
      auth::write32(payload,KIND); auth::write32(payload+4,entry.total);
      auth::write32(payload+8,word); auth::write32(payload+12,uint32_t(mask));
      auth::write32(payload+16,uint32_t(mask>>32));
      if (!emit(0,payload,sizeof(payload),entry.id,0,true)) return false;
      attempted[k]=now; ++hints; ++state.selective_wants; requested_fragments+=frames-entry.received;
      if (!state.repair_requested[k]) state.repair_requested[k]=now;
      return true;
    }
  }
  if (!emit(0,&one,1,body_id(k),0,true)) return false;
  if (at && at!=UINT64_MAX) { attempted[k]=UINT64_MAX; ++full_fallbacks; }
  return true;
}

// A stale or conflicting hint has no authority and cannot displace a live task.
// The issued raw body pointer and extent in state are immutable after made[k].
TC_FN bool accept(uint32_t k,uint32_t peer,const uint8_t* id,const uint8_t* p) {
  if (peer>=N || !peer || k>=live.published || !arrival::mixed(k) ||
      !arrival::known(k) || !atomicAdd(&arrival::made[k],0u) || !source_holds(k)) {
    // A hint for a range the source ring no longer holds: its fragments from the leader's archive.
    if (peer && peer<N && k<live.published && !source_holds(k) && equal(id,body_id(k),32) &&
        auth::read32(p+4)==state.sizes[k])
      archive_serve::want(peer,k,true,auth::read32(p+8),
                          uint64_t(auth::read32(p+12)) | (uint64_t(auth::read32(p+16))<<32));
    ++ignored; FRAG_TRACE(id,auth::read32(p+8),peer,live.who,frag_trace::EXTENT_IGNORED); return true;
  }
  __threadfence();
  const uint32_t bytes=auth::read32(p+4),word=auth::read32(p+8);
  const uint64_t mask=uint64_t(auth::read32(p+12)) | (uint64_t(auth::read32(p+16))<<32);
  const uint32_t frames=transport::count(state.sizes[k]);
  auto& task=state.repair[peer];
  auto& row=by_range[k][peer];
  if (!equal(id,body_id(k),32) || arrival::id_width(id)!=state.counts[k] ||
      bytes!=state.sizes[k] || !mask || (mask & ~repair_word_mask(frames,word)) ||
      row.mask || task.missing) { ++ignored; FRAG_TRACE(id,word,peer,live.who,frag_trace::EXTENT_IGNORED); return true; }
  task.range=k; task.word=word;
  __threadfence();
  *reinterpret_cast<volatile uint64_t*>(&task.missing)=mask;
  __threadfence();
  if (!source_holds(k)) {
    *reinterpret_cast<volatile uint64_t*>(&task.missing)=0;
    archive_serve::want(peer,k,true,word,mask);
    ++ignored; FRAG_TRACE(id,word,peer,live.who,frag_trace::EXTENT_IGNORED);
    return true;
  }
  FRAG_TRACE_MASK(id,word,mask,peer,live.who,frag_trace::EXTENT_RX);
  row.word=word; row.mask=mask; row.accepted_at=now_ns(); queued=true; ++accepted; accepted_fragments+=__popcll(mask);
  if (!state.repair_accepted[k]) state.repair_accepted[k]=now_ns();
  return true;
}
TC_FN void sent(uint32_t k,uint32_t peer,uint32_t index) {
  auto& row=by_range[k][peer];
  const uint32_t remaining=state.sizes[k]-index*transport::FRAGMENT_BYTES;
  ++row.packets; row.bytes+=min(remaining,uint32_t(transport::FRAGMENT_BYTES));
  row.last_index_plus_one=index+1;
  row.last_sent=now_ns();
  if (!row.first_sent) row.first_sent=row.last_sent;
}
} // namespace mixed_extent

extern "C" __global__ void tc_term_mixed_extent_repair(uint32_t enable,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace mixed_extent;
  if (enable==1 && live.who<N && arrival::mixed_enabled && arrival::close_mode &&
      state.configured && !state.taken && !live.published && !state.selective_repair &&
      !word_repair::continuation && (live.who || detached_bulk)) enabled=true;
  out[0]=enabled; out[1]=hints; out[2]=requested_fragments; out[3]=accepted;
  out[4]=accepted_fragments; out[5]=state.repair_frames; out[6]=full_fallbacks; out[7]=ignored;
}

extern "C" __global__ void tc_term_mixed_extent_rows(uint64_t* out) {
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=state.count*N) return;
  const auto& row=mixed_extent::by_range[i/N][i%N];
  auto* dst=out+12*i;
  dst[0]=row.word; dst[1]=row.mask; dst[2]=row.accepted_at; dst[3]=row.first_sent;
  dst[4]=row.last_sent; dst[5]=row.packets; dst[6]=row.bytes; dst[7]=row.last_index_plus_one;
  dst[8]=row.rewinds; dst[9]=row.last_rewind_from;
  // The driver stops and synchronizes the separate bulk issuer before readback.
  const uint32_t k=i/N, cursor=state.send_next[k][i%N];
  dst[10]=cursor;
  dst[11]=row.completed_replay_bytes+(row.rewinds ?
      min(uint64_t(state.sizes[k]),uint64_t(cursor)*transport::FRAGMENT_BYTES) : 0);
}
