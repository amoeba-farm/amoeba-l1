// Included inside funded, on the detached leader only. The bulk stream serializes
// complete submissions; a range ordinal never changes identity during this fixed term.
namespace span_tx {
constexpr uint32_t NATIVE=2*STRIPE_RUN, TILES=128, THREADS=128;
static_assert(NATIVE==32 && N==4);
struct Tile {
  uint32_t range, first, native, peers[N-1], npeer, step, phase[NATIVE/2];
  uint64_t first_ticket, ordinal[N-1];
};
struct Batch {
  Tile tiles[TILES];
  uint32_t count, next, publishing, ready[TILES], peers, cohort;
  bool scalar;
  uint64_t first_ticket;
};
__device__ Batch batch;
__device__ bool enabled;
__device__ uint64_t batches, empty, fallbacks, linked_ranges, tiles_done, records_done;
__device__ uint64_t interior_records, early_heads, final_heads, commit_runs, max_run, independent_younger;
__device__ uint64_t incomplete, scalar_records;
__device__ uint32_t next_peer;
struct Demand { uint32_t range, right, first, end; bool common; };
// A destination may move to a younger range only after this plan already
// covers its own earlier cursor. Other destinations cannot pin that frontier.
TC_FN void seek(Demand& d,uint32_t peer) {
  for (;d.range<d.right;++d.range) {
    const uint32_t k=d.range;
    // A range the ring retired meanwhile (its slot may be a later range's) went to every follower: skip it.
    if (RANGE_RING_ON && k && !test_keep_retired_cursor && !range_ring::held(k)) continue;
    if (arrival::mixed(k)) {
      // A range this peer already has all of needs nothing from the planner: skip it. A range not sendable yet
      // (not made, or its ingress not ready) must not hold back a later range the peer needs either: followers take
      // bodies in any order inside their window (a rewind already sends an older range after newer ones). Before,
      // the seek stopped at the first such range, and a cursor behind the tip starved every range after it
      // (the whole-chain stall). TEST keep_retired_cursor keeps the rule before.
      if (!test_keep_retired_cursor && atomicAdd(&arrival::made[k],0u) &&
          state.send_next[k][peer]>=transport::count(state.sizes[k])) continue;
      d.end=tx_sendable(k);  // acquires the final extent and ordinal table
      if (!d.end || !api_source::ready(k)) {
        if (test_keep_retired_cursor) break;
        continue;
      }
      d.common=body_pack::arrival_codec(k) && !(capacity_pairs && body_pack::fixed(k));
    } else {
      d.end=transport::count(state.sizes[k]);
      d.common=false;
    }
    d.first=state.send_next[k][peer];
    if (d.first<d.end) return;
  }
  d.range=d.right; // exhausted or unsealed, retry from the real cursor next turn
}
TC_FN void plan(uint32_t peers,uint32_t cohort) {
  auto& b=batch;
  b.count=b.next=b.publishing=0; b.scalar=false;
  b.peers=peers; b.cohort=cohort; b.first_ticket=bulk_endpoint.produced;
  ++batches;
  bulk_endpoint.tail_seen=bridge::load_volatile(bulk_endpoint.wire.out_tail);
  const uint64_t used=b.first_ticket-bulk_endpoint.tail_seen;
  const uint32_t cap=bulk_endpoint.wire.out_capacity;
  uint32_t room=used<cap ? min(cooperative_tx_budget,uint32_t(cap-used)) : 0u;
  const uint32_t first=window_credit ? eligible_from(0,snapshot_cap,peers) : first_pending_to(snapshot_cap);
  Demand d[N]{};
  uint32_t choose=1,oldest=snapshot_cap;
  for (uint32_t peer=1;peer<N;++peer) {
    if (!(peers&(1u<<peer))) continue;
    d[peer].right=window_credit ? min(snapshot_cap,lease_right[peer]) : snapshot_cap;
    d[peer].range=window_credit ? first_peer[peer] : first;
    seek(d[peer],peer);
    if (d[peer].range<d[peer].right && d[peer].range<oldest) {
      oldest=d[peer].range; choose=peer;
    }
  }
  if (next_peer) choose=next_peer;
  bool multiple=false;
  while (room && b.count<TILES) {
    uint32_t lead=0,lowest=snapshot_cap;
    for (uint32_t i=0;i<N-1;++i) {
      const uint32_t peer=1+(choose-1+i)%(N-1);
      if (d[peer].range>=d[peer].right) continue;
      lowest=min(lowest,d[peer].range);
      if (!lead) lead=peer;
    }
    if (!lead) break;
    const uint32_t k=d[lead].range,begin=d[lead].first;
    if (!d[lead].common) { b.scalar=!b.count; break; }
    auto& t=b.tiles[b.count];
    t.range=k; t.first=begin; t.npeer=0; t.step=1;
    for (uint32_t i=0;i<N-1 && t.npeer<room;++i) {
      const uint32_t peer=1+(lead-1+i)%(N-1);
      if (d[peer].range<d[peer].right && d[peer].range==k && d[peer].first==begin)
        t.peers[t.npeer++]=peer;
    }
    t.native=min(min((begin&1u) ? 1u : NATIVE,d[lead].end-begin),room/t.npeer);
    for (uint32_t j=0;j<t.npeer;++j) {
      const uint32_t peer=t.peers[j];
      d[peer].first+=t.native;
      if (d[peer].first==d[peer].end) { ++d[peer].range; seek(d[peer],peer); }
    }
    if (k>lowest) ++independent_younger;
    if (b.count && k!=b.tiles[0].range) multiple=true;
    choose=1+lead%(N-1); next_peer=choose;
    room-=t.npeer*t.native;
    b.ready[b.count++]=0;
  }
  if (!b.count) { if (b.scalar) ++fallbacks; else ++empty; }
  else if (multiple) ++linked_ranges;
}
} // namespace span_tx
extern "C" __global__ void tc_term_span_enable(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  *out=0;
  if (live.who || !detached_bulk || !native_tx_waves || !body_pack::arrival_interior ||
      !arrival::mixed_enabled || !arrival::ingress_root || !arrival::close_mode ||
      !state.local_delivery || live.published || state.taken || bulk_leases) return;
  span_tx::enabled=true; *out=1;
}
extern "C" __global__ void tc_term_span_plan() {
  if (!span_tx::enabled || blockIdx.x || blockDim.x!=32*TX_WARPS) return;
  bulk_transfer_turn(true);
}
namespace span_tx {
TC_FN void qualify(Tile& t) {
  if (t.native!=NATIVE || (t.first&1u) ||
      uint64_t(t.first+NATIVE)*transport::FRAGMENT_BYTES>state.sizes[t.range]) return;
  const uint32_t lane=threadIdx.x%32,warp=threadIdx.x/32;
  const auto* body=state.source+state.offsets[t.range];
  for (uint32_t i=warp;i<NATIVE/2;i+=THREADS/32) {
    const uint32_t phase=exact_interior_phase(body,t.range,(t.first+2*i)*transport::FRAGMENT_BYTES,lane);
    if (!lane) t.phase[i]=phase;
  }
  __syncthreads();
  if (!threadIdx.x) {
    uint32_t i=0;
    while (i<NATIVE/2 && t.phase[i]<body_pack::STRIDE) ++i;
    if (i==NATIVE/2) t.step=2;
  }
}
TC_FN uint32_t packets(const Tile& t) {return t.native/t.step;}
TC_FN uint64_t physical(const Tile& t,uint32_t packet,uint32_t destination,uint32_t& distance) {
  const uint32_t cycle=packet/STRIPE_RUN;
  const uint32_t run=min(STRIPE_RUN,packets(t)-cycle*STRIPE_RUN);
  distance=(t.npeer-1-destination)*run;
  return t.first_ticket+cycle*STRIPE_RUN*t.npeer+destination*run+packet%STRIPE_RUN;
}
TC_FN void emit(const Tile& t,transport::Frame& frame) {
  const uint32_t warp=threadIdx.x/32,lane=threadIdx.x%32,total=state.sizes[t.range],n=packets(t);
  const auto* body=state.source+state.offsets[t.range];
  for (uint32_t i=warp;i<n;i+=THREADS/32) {
    const uint32_t frag=t.first+t.step*i,begin=frag*transport::FRAGMENT_BYTES;
    if (t.step==2) body_pack::interior_pack(body+begin,t.phase[i],frame.bytes+body_pack::HEADER,lane);
    else {
      const uint32_t bytes=min(uint32_t(transport::FRAGMENT_BYTES),total-begin);
      for (uint32_t j=lane;j<bytes;j+=32) frame.bytes[body_pack::HEADER+j]=body[begin+j];
    }
    for (uint32_t j=0;j<t.npeer;++j) {
      const uint32_t peer=t.peers[j];
      uint32_t length=0;
      if (!lane) {
        if (t.step==2) {
          transport::encode_header(frame,body_pack::INTERIOR_PAYLOAD,body_id(t.range),0,1,peer+1,length);
          body_pack::restore_native_tag(frame,body_pack::INTERIOR_TAG);
          auth::write32(frame.bytes+90,total); auth::write32(frame.bytes+94,frag);
        } else {
          transport::encode_header(frame,total,body_id(t.range),frag,1,peer+1,length);
          const uint8_t tag[16]="TC/batch/v1";
          body_pack::restore_native_tag(frame,tag);
        }
      }
      length=__shfl_sync(0xffffffffu,length,0);
      if (lane<16 && length+lane<((length+15)&~15u)) frame.bytes[length+lane]=0;
      __syncwarp();
      uint32_t distance=0;
      const uint64_t ticket=physical(t,i,j,distance);
      store_wave_packet(bulk_endpoint,frame,ticket,length,peer,lane,distance,
                        body_port(peer,bulk_endpoint.wire.peers[peer].port[1],t.ordinal[j]+i));
      __syncwarp();
    }
  }
}
TC_FN void commit(const Tile& t) {
  const uint32_t n=packets(t), records=n*t.npeer, k=t.range;
  for (uint32_t j=0;j<t.npeer;++j) {
    const uint32_t peer=t.peers[j];
    state.send_next[k][peer]=t.first+t.native;
    stripe_sent[peer]+=n;
    if (t.step==2) body_pack::arrival_pair_tx[peer]+=n;
  }
  tx_peer[k]=(t.peers[t.npeer-1]+1)%N;
  ++native_tx_wave_count; native_tx_wave_records+=records;
  if (t.step==2) { interior_tx_records+=records; interior_records+=records; }
  ++tiles_done; records_done+=records;
  bulk_endpoint.produced+=records;
  uint32_t finished=0;
  const uint32_t fragments=transport::count(state.sizes[k]);
  for (uint32_t peer=0;peer<N;++peer)
    if (state.send_next[k][peer]==fragments) finished|=1u<<peer;
  stamp_bulk_send(k,finished);
}
// One nonblocking claim per completed tile. A finite later kernel drains any
// ready prefix a failed claimant left behind. No CTA waits for another CTA.
TC_FN void release_prefix(bool final) {
  auto& b=batch;
  uint32_t free=0;
  if (!CheckedPairs(b.publishing).compare_exchange_strong(free,1u,cuda::memory_order_acquire,
                                                          cuda::memory_order_relaxed)) return;
  const uint32_t start=b.next;
  while (b.next<b.count && CheckedPairs(b.ready[b.next]).load(cuda::memory_order_acquire)) {
    commit(b.tiles[b.next]);
    ++b.next;
  }
  if (b.next>start) {
    __threadfence_system();
    bridge::store_volatile(bulk_endpoint.wire.out_head,bulk_endpoint.produced);
    // Ensure a later publisher cannot overtake this writer's mapped head store.
    __threadfence_system();
    if (final) ++final_heads; else ++early_heads;
    ++commit_runs; max_run=max(max_run,uint64_t(b.next-start));
  }
  CheckedPairs(b.publishing).store(0u,cuda::memory_order_release);
}
} // namespace span_tx
extern "C" __global__ void tc_term_span_qualify() {
  if (!span_tx::enabled || blockDim.x!=span_tx::THREADS) return;
  for (uint32_t t=blockIdx.x;t<span_tx::batch.count;t+=gridDim.x) {
    span_tx::qualify(span_tx::batch.tiles[t]);
    __syncthreads();
  }
}
extern "C" __global__ void tc_term_span_layout() {
  if (threadIdx.x || blockIdx.x || !span_tx::enabled) return;
  auto& b=span_tx::batch;
  uint64_t ticket=b.first_ticket,ordinal[N];
  for (uint32_t p=1;p<N;++p) ordinal[p]=stripe_sent[p];
  for (uint32_t i=0;i<b.count;++i) {
    auto& t=b.tiles[i]; const uint32_t n=span_tx::packets(t);
    t.first_ticket=ticket; ticket+=n*t.npeer;
    for (uint32_t j=0;j<t.npeer;++j) { const uint32_t p=t.peers[j]; t.ordinal[j]=ordinal[p]; ordinal[p]+=n; }
  }
}
extern "C" __global__ void tc_term_span_emit() {
  if (!span_tx::enabled || blockDim.x!=span_tx::THREADS) return;
  __shared__ transport::Frame frames[span_tx::THREADS/32];
  auto& b=span_tx::batch;
  for (uint32_t i=blockIdx.x;i<b.count;i+=gridDim.x) {
    span_tx::emit(b.tiles[i],frames[threadIdx.x/32]);
    __threadfence_system(); __syncthreads();
    if (!threadIdx.x) {
      CheckedPairs(b.ready[i]).store(1u,cuda::memory_order_release);
      span_tx::release_prefix(false);
    }
    __syncthreads();
  }
}
extern "C" __global__ void tc_term_span_finish() {
  if (blockIdx.x || !span_tx::enabled || blockDim.x!=32*TX_WARPS) return;
  auto& b=span_tx::batch;
  if (!threadIdx.x && b.count) {
    span_tx::release_prefix(true);
    span_tx::incomplete+=b.next!=b.count;
  }
  __syncthreads();
  __shared__ transport::Frame frames[TX_WARPS];
  if (b.scalar) transfer_cooperative(frames,b.peers);
  __syncthreads();
  if (!threadIdx.x) {
    const uint64_t records=bulk_endpoint.produced-b.first_ticket;
    if (b.scalar) span_tx::scalar_records+=records;
    if (bulk_majority_peers) bulk_cohort_records[b.cohort]+=records;
  }
}
extern "C" __global__ void tc_term_span_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace span_tx;
  out[0]=batches; out[1]=empty; out[2]=fallbacks; out[3]=linked_ranges; out[4]=tiles_done;
  out[5]=records_done; out[6]=interior_records; out[7]=early_heads; out[8]=final_heads;
  out[9]=max_run; out[10]=batch.next; out[11]=batch.count; out[12]=independent_younger;
  out[13]=incomplete; out[14]=scalar_records;
}
