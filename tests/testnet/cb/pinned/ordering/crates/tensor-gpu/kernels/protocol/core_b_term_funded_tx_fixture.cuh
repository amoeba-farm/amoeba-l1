#include "../../../../tests/core_b_tx_hold_stats.cuh"  // outbound ring holds
// Included by the fixed-committee funded stream fixture. The owner CTA is
// the only writer of the UDP ring head. Each warp makes one fragment and
// publishes its bytes before lane zero advances the shared host-visible head.
namespace funded {
constexpr uint32_t TX_WARPS = 8;
__device__ uint32_t cooperative_tx_budget;
__device__ uint32_t cooperative_tx_peer_run = 1;
__device__ RangeArray<uint32_t> tx_peer;

extern "C" __global__ void tc_term_funded_tx_mode(uint32_t budget) {
  if (blockIdx.x || threadIdx.x || live.who != 0) return;
  if (budget > 4096) { live.error = 28; return; }
  if (budget) {
    const auto& wire = endpoints[0].wire;
    for (uint32_t to = 0; to < N; ++to) {
      if (!(wire.peers[to].flags & TC_WIRE_PEER_PRESENT)) {
        live.error = 26;
        return;
      }
    }
  }
  cooperative_tx_budget = budget;
}

extern "C" __global__ void tc_term_funded_tx_peer_run(uint32_t records) {
  if (blockIdx.x || threadIdx.x || live.who != 0) return;
  if (!records || records > TX_WARPS || live.published) { live.error = 28; return; }
  cooperative_tx_peer_run = records;
}

struct TxPart {
  uint32_t to, index, length;
  uint16_t port;  // the destination port: one of the follower's body stripes
#if TC_CB_TERM_EXTERNAL_API
  bool packed;
#endif
};

#if TC_CB_TERM_EXTERNAL_API
constexpr uint32_t PAIRS_PER_BODY=(batch::WIRE_BYTES+body_pack::PAIR-1)/body_pack::PAIR;
__device__ RangeArray<uint32_t> checked_pairs;
using CheckedPairs = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
// Stage B: a range closed early changes its layout
// while the transmit path may be checking its pairs under the configured one. The checked count is
// stored with the width it was computed for, and counts only while the range still has that width;
// pairs checked for another width are checked again. (A flag set after the close, as before, could be
// consumed by a check that still read the configured layout: every follower then rebuilt one short
// body from projected rows that were never materialized, refused its root and asked again, for ever.)
constexpr uint32_t CHECKED_PAIRS_BITS=10;
static_assert(PAIRS_PER_BODY<(1u<<CHECKED_PAIRS_BITS));
TC_FN uint32_t checked_tag(uint32_t width, uint32_t pairs) {
#if TC_CB_TERM_ARRIVAL
  if (arrival::close_mode) return width<<CHECKED_PAIRS_BITS | pairs;
#endif
  return pairs;
}
// The pairs a stored value counts for a range of `width` (0 when it was checked at another width).
TC_FN uint32_t checked_for(uint32_t value, uint32_t width) {
#if TC_CB_TERM_ARRIVAL
  if (arrival::close_mode) return value>>CHECKED_PAIRS_BITS==width ? value&((1u<<CHECKED_PAIRS_BITS)-1) : 0;
#endif
  return value;
}
TC_FN uint32_t checked_pair_count(uint32_t k) {
#if TC_CB_TERM_ARRIVAL
  return checked_for(CheckedPairs(checked_pairs[k]).load(cuda::memory_order_acquire),state.counts[k]);
#else
  return CheckedPairs(checked_pairs[k]).load(cuda::memory_order_acquire);
#endif
}
__device__ RangeArray<bool[PAIRS_PER_BODY]> packed_pairs;

// Check the predicted bytes once, after the API prefix makes the entire
// pair immutable. An attached cache also materializes the retained bytes
// once here for all peers and any later repair.
__device__ void check_pairs(uint32_t first, uint32_t budget, uint32_t warp, uint32_t lane) {
#if TC_CB_TERM_ARRIVAL  // stage B snapshots the layout too; without the switch, the trunk's loop head
#if TC_CB_TERM_API_GRID_RX
  __shared__ uint32_t prefix_snapshot, count_snapshot, total_snapshot, api_snapshot;
#endif
  for (uint32_t k=first; k<tx_limit() && budget; ++k) {
    body_pack::Layout layout{state.counts[k],state.sizes[k]};
    uint32_t available;
#if TC_CB_TERM_API_GRID_RX
    // A single snapshot keeps all lanes on the same side of the barriers. Stage B: the layout too (a
    // range closed early changes its count and size while this runs; threads that read different
    // layouts would take different branches around the barriers).
    if (api_source::grid_rx_enabled) {
      if (!threadIdx.x) {
        count_snapshot=state.counts[k]; total_snapshot=state.sizes[k];
        __threadfence_block();
        api_snapshot=body_pack::from_api(k) && state.counts[k]==count_snapshot && state.sizes[k]==total_snapshot;
        prefix_snapshot=api_snapshot ? tx_sendable(k) : 0;
      }
      __syncthreads();
      available=prefix_snapshot;
      layout={count_snapshot,total_snapshot};
      const bool api=api_snapshot;
      __syncthreads();
      if (!api) continue;
    } else
#endif
    {
      if (!body_pack::from_api(k)) continue;
      available=tx_sendable(k);
    }
    const uint32_t fragments=transport::count(layout.total);
    // Stage B: the count only holds for the width it was checked at. Only this kernel writes it (thread 0,
    // after the barrier below), so every thread reads the same value here.
    const uint32_t first_pair=checked_for(CheckedPairs(checked_pairs[k]).load(cuda::memory_order_acquire),layout.count);
#else
#if TC_CB_TERM_API_GRID_RX
  __shared__ uint32_t prefix_snapshot;
#endif
  for (uint32_t k=first; k<tx_limit() && budget; ++k) {
    if (!body_pack::from_api(k)) continue;
    const body_pack::Layout layout{state.counts[k],state.sizes[k]};
    uint32_t available;
#if TC_CB_TERM_API_GRID_RX
    // A single snapshot keeps all lanes on the same side of the barriers.
    if (api_source::grid_rx_enabled) {
      if (!threadIdx.x) prefix_snapshot=tx_sendable(k);
      __syncthreads();
      available=prefix_snapshot;
      __syncthreads();
    } else
#endif
    available=tx_sendable(k);
    const uint32_t fragments=transport::count(layout.total);
    const uint32_t first_pair=checked_pair_count(k);
#endif
    const uint32_t end=min(first_pair+budget,(available+uint32_t(available==fragments))/2);
    if (end==first_pair) continue;
    const auto* source=state.source+state.offsets[k];
    auto* cache=body_pack::transmit_cache;
    if (cache) cache+=body_pack::cache_offsets[k];
#if TC_CB_TERM_API_GRID_RX
    uint32_t prepared = 0;
#endif
    for (uint32_t i=first_pair+warp; i<end; i+=TX_WARPS) {
      const auto piece=body_pack::part(layout,2*i);
      bool packed = false;
      if (body_pack::wire_payload(piece) < piece.size) {
#if TC_CB_TERM_API_GRID_RX
        packed = body_pack::projected_ingress_pair(k, layout, piece, lane);
        prepared += packed;
#endif
        if (!packed) packed = cache ? body_pack::fits<true>(layout,piece,source,cache,lane) :
                                     body_pack::fits<false>(layout,piece,source,nullptr,lane);
      }
      if (!lane) packed_pairs[k][i]=packed;
    }
#if TC_CB_TERM_API_GRID_RX
    if (!lane && prepared) atomicAdd(&body_pack::ingress_projection_reused[k], prepared);
#endif
    __syncthreads();
    // The join makes every packed flag and immutable cache write visible to
    // this lane before publishing the checked prefix to the repair CTA.
#if TC_CB_TERM_ARRIVAL
    if (!threadIdx.x) CheckedPairs(checked_pairs[k]).store(checked_tag(layout.count,end),cuda::memory_order_release);
#else
    if (!threadIdx.x) CheckedPairs(checked_pairs[k]).store(end,cuda::memory_order_release);
#endif
    __syncthreads();
    budget-=end-first_pair;
  }
}
// One owner reserves a contiguous ring interval. All warps fill independent
// packets from the same immutable, checked packed cache before any are visible.
__device__ uint32_t packed_tx_wave;
__device__ bool packed_tx_shared_payload, packed_tx_wire_refs;
__device__ uint64_t packed_tx_waves, packed_tx_wave_records;
__device__ uint64_t packed_tx_reference_records;

extern "C" __global__ void tc_term_funded_tx_wave(uint32_t pairs) {
  if (blockIdx.x || threadIdx.x || live.who) return;
  if (live.published || pairs < TX_WARPS || pairs > 32 || !body_pack::transmit_cache) {
    live.error = 28;
    return;
  }
  packed_tx_wave = pairs;
}

extern "C" __global__ void tc_term_funded_tx_shared_payload() {
  if (!blockIdx.x && !threadIdx.x && live.who == 0 && packed_tx_wave && !live.published)
    packed_tx_shared_payload = true;
}
extern "C" __global__ void tc_term_funded_tx_wire_refs() {
  if (blockIdx.x || threadIdx.x || live.who) return;
  if (!packed_tx_wave || live.published || !(endpoints[0].wire.flags & TC_WIRE_ATTACH_TX_REFS)) {
    live.error = 87;
    return;
  }
  packed_tx_wire_refs = true;
}
extern "C" __global__ void tc_term_funded_tx_wire_ref_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out = packed_tx_reference_records;
}
extern "C" __global__ void tc_term_funded_tx_wave_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = packed_tx_waves;
  out[1] = packed_tx_wave_records;
}

struct PackedWave {
  uint64_t produced;
  uint32_t begin, peers[N], count, pairs;
};

TC_FN void wave_header(transport::Frame& frame, uint32_t payload, uint32_t range, uint32_t index,
                       uint32_t total, uint32_t peer, uint32_t& length) {
  transport::encode_header(frame, payload, body_id(range), 0, 1, peer+1, length);
  body_pack::restore_native_tag(frame, body_pack::TAG);
  auth::write32(frame.bytes+90,total);
  auth::write32(frame.bytes+94,index);
}

TC_FN void store_wave_packet(TxEndpoint& e, const transport::Frame& frame, uint64_t ticket, uint32_t length,
                             uint32_t peer_id, uint32_t lane, uint32_t owner_distance = 0, uint16_t port = 0) {
  auto& record = reinterpret_cast<tc_wire_record*>(e.wire.out_records)[ticket & (e.wire.out_capacity - 1)];
  const auto* src = reinterpret_cast<const uint4*>(frame.bytes);
  auto* dst = reinterpret_cast<uint4*>(record.bytes);
  const uint32_t copied = owner_distance ? body_pack::HEADER : length;
  for (uint32_t i=lane;i<(copied+15)/16;i+=32) dst[i]=src[i];
  if (!lane) {
    const auto& peer=e.wire.peers[peer_id];
    record.length=length;
    record.lane=1;
    record.pad0=uint16_t(owner_distance);
    record.addr=peer.addr;
    record.port=port ? port : peer.port[1];
    record.pad1=owner_distance ? body_pack::HEADER : 0;
  }
}
// The ordered owner packs multiple repair records per warp when a peer has a
// backlog. Publish the ring head only after all records have been written.
__device__ void send_word_flight_warps(transport::Frame (&frames)[TX_WARPS]) {
  if (live.error || !word_repair::ready_peers) return;
  auto& endpoint=endpoints[0];
  const uint32_t warp=threadIdx.x/32,lane=threadIdx.x%32;
  constexpr uint32_t REPAIR_WAVE = 64;
  __shared__ uint32_t count,range[REPAIR_WAVE],index[REPAIR_WAVE],slot[REPAIR_WAVE],next_turn;
  __shared__ uint8_t widths[REPAIR_WAVE];
  const bool packed_mode=word_repair::continuation>=5;
  const uint32_t depth=word_repair::pending_width();
  for (uint32_t peer=0;peer<N;++peer) {
    if (!(word_repair::ready_peers&(1u<<peer))) continue;
    if (!threadIdx.x) {
      if (endpoint.produced-endpoint.tail_seen+REPAIR_WAVE>endpoint.wire.out_capacity)
        endpoint.tail_seen=bridge::load_volatile(endpoint.wire.out_tail);
      const uint64_t used=endpoint.produced-endpoint.tail_seen;
      const uint32_t room=used<endpoint.wire.out_capacity ?
          min(REPAIR_WAVE,uint32_t(endpoint.wire.out_capacity-used)) : 0u;
      if (!room) tc_tx_hold(0);  // section 12.11
      uint64_t mask[2*word_repair::WIDTH+1];
      mask[depth]=state.repair[peer].missing;
      for (uint32_t i=0;i<depth;++i) mask[i]=word_repair::backlog[peer][i].missing;
      next_turn=word_repair::turn[peer];
      count=0;
      uint32_t chosen=depth+1;
      for (uint32_t i=0;i<room;++i) {
        if (packed_mode) {
          // Contiguous packet indices allow cooperative receive after a hole.
          // Pick the oldest range/word at the start of each run of bits.
          if (chosen>depth || !mask[chosen]) {
            uint64_t oldest=UINT64_MAX;
            chosen=depth+1;
            for (uint32_t j=0;j<=depth;++j) {
              if (!mask[j]) continue;
              const auto& task=j==depth ? state.repair[peer] : word_repair::backlog[peer][j];
              const uint64_t position=(uint64_t(task.range)<<32)|task.word;
              if (position<oldest) { oldest=position; chosen=j; }
            }
            if (chosen>depth) break;
          }
        } else {
          chosen=depth;
          for (uint32_t j=0;j<depth;++j) {
            const uint32_t candidate=(next_turn+j)%depth;
            if (mask[candidate]) { chosen=candidate; break; }
          }
          if (!mask[chosen]) break;
        }
        const auto& task=chosen==depth ? state.repair[peer] : word_repair::backlog[peer][chosen];
        const uint32_t bit=__ffsll(mask[chosen])-1,native=task.word*64+bit,k=task.range;
        const bool pair=packed_mode && !(bit&1u) && ((mask[chosen]>>bit)&3u)==3u &&
            body_pack::enabled && body_pack::transmit_cache && body_pack::from_api(k) &&
            native/2<checked_pair_count(k) && packed_pairs[k][native/2];
        const uint32_t width=pair ? 2u : 1u;
        slot[count]=chosen;range[count]=k;index[count]=native;widths[count]=uint8_t(width);
        mask[chosen]&=~(((uint64_t(1)<<width)-1u)<<bit);
        if (!packed_mode && chosen!=depth) next_turn=(chosen+1)%depth;
        ++count;
      }
    }
    __syncthreads();
    for (uint32_t j=warp;j<count;j+=TX_WARPS) {
      auto& frame=frames[warp];
      const uint32_t k=range[j],i=index[j];
      uint32_t length=0;
      if (widths[j]==2) {
        const body_pack::Layout layout{state.counts[k],state.sizes[k]};
        const auto piece=body_pack::part(layout,i);
        const uint32_t payload=body_pack::wire_payload(piece);
        if (!lane) wave_header(frame,payload,k,i,layout.total,peer,length);
        auto* output=frame.bytes+body_pack::HEADER;
        body_pack::copy_cached(piece,body_pack::transmit_cache+body_pack::cache_offsets[k],output,lane);
        for (uint32_t off=piece.length+lane;off<payload;off+=32) output[off]=0;
        length=__shfl_sync(0xffffffffu,length,0);
      } else {
        if (!lane) {
          transport::encode_header(frame,state.sizes[k],body_id(k),i,1,peer+1,length);
          const uint8_t tag[16]="TC/batch/v1";
          body_pack::restore_native_tag(frame,tag);
        }
        length=__shfl_sync(0xffffffffu,length,0);
        const uint32_t header=transport::FRAME_HEADER+transport::HEADER_BYTES;
        const uint8_t* bytes=state.source+state.offsets[k]+i*transport::FRAGMENT_BYTES;
        for (uint32_t off=header+lane;off<length;off+=32) frame.bytes[off]=bytes[off-header];
      }
      for (uint32_t off=length+lane;off<((length+15)&~15u);off+=32) frame.bytes[off]=0;
      __syncwarp();
      store_wave_packet(endpoint,frame,endpoint.produced+j,length,peer,lane);
      __syncwarp();
    }
    if (warp<count) __threadfence_system();
    __syncthreads();
    if (!threadIdx.x && count) {
      for (uint32_t j=0;j<count;++j) {
        auto& task=slot[j]==depth ? state.repair[peer] : word_repair::backlog[peer][slot[j]];
        const uint32_t k=range[j],i=index[j];
        const uint32_t width=widths[j];
        task.missing&=~(((uint64_t(1)<<width)-1u)<<(i%64));
        for (uint32_t half=0;half<width;++half) {
          word_repair::record(k,peer,word_repair::SEND,i+half);
          FRAG_TRACE(body_id(k),i+half,0,peer,frag_trace::REPAIR_SEND);
        }
        word_repair::packed_repairs+=uint32_t(width==2);
        if (word_repair::watched(k) && !word_repair::trace(k).first_sent[peer][i/64])
          word_repair::trace(k).first_sent[peer][i/64]=now_ns();
        if (!state.repair_sent[k]) state.repair_sent[k]=now_ns();
      }
      word_repair::turn[peer]=next_turn;
      bool remains=state.repair[peer].missing!=0;
      for (uint32_t j=0;j<depth;++j)
        remains|=word_repair::backlog[peer][j].missing!=0;
      if (!remains) word_repair::ready_peers&=~(1u<<peer);
      state.repair_frames+=count;
      endpoint.produced+=count;__threadfence_system();
      bridge::store_volatile(endpoint.wire.out_head,endpoint.produced);
    }
    __syncthreads();
  }
}

__device__ __noinline__ uint32_t transfer_packed_wave(uint32_t k, uint32_t budget,
                                                        transport::Frame& frame, uint32_t peers) {
  auto& e = tx_endpoint();
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __shared__ PackedWave wave;
  const uint32_t run = cooperative_tx_peer_run;
  if (!threadIdx.x) {
    wave.pairs = 0;
    wave.count = 0;
    const uint32_t limit = tx_limit();
    if (k < limit && body_pack::from_api(k) && budget >= run) {
      const uint32_t fragments = transport::count(state.sizes[k]);
      const uint32_t available = tx_sendable(k);
      const uint32_t checked = min(checked_pair_count(k), (available + uint32_t(available == fragments)) / 2);
      wave.begin = fragments;
      bool aligned = true;
      for (uint32_t i = 0; i < N; ++i) {
        const uint32_t peer = (tx_peer[k] + i) % N;
        if (!(peers & (1u << peer)) || (window_credit && (!peer || k>=lease_right[peer]))) continue;
        const uint32_t index = state.send_next[k][peer];
        if (index == fragments) continue;
        if (!wave.count) wave.begin = index;
        aligned &= index == wave.begin && (index & 1u) == 0;
        wave.peers[wave.count++] = peer;
      }
      if (aligned && wave.count && checked > wave.begin / 2) {
        const uint64_t used = e.produced - e.tail_seen;
        if (used + uint64_t(wave.count)*packed_tx_wave > e.wire.out_capacity)
          e.tail_seen = bridge::load_volatile(e.wire.out_tail);
        const uint64_t pending = e.produced - e.tail_seen;
        const uint64_t free = pending < e.wire.out_capacity ? e.wire.out_capacity - pending : 0;
        const uint32_t slots = free < budget ? uint32_t(free) : budget;
        if (free < uint64_t(wave.count) * run) tc_tx_hold(1);  // section 12.11
        const uint32_t pairs = min(min(packed_tx_wave, slots / wave.count), checked - wave.begin / 2);
        if (pairs >= run) {
          wave.pairs = pairs;
          wave.produced = e.produced;
        }
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    const bool fits = lane < wave.pairs && packed_pairs[k][wave.begin / 2 + lane];
    const uint32_t mask = __ballot_sync(0xffffffffu, fits);
    if (!lane) {
      const uint32_t safe = mask == UINT32_MAX ? 32 : __ffs(~mask) - 1;
      wave.pairs = safe - safe % run;
    }
  }
  __syncthreads();
  const uint32_t count = wave.count * wave.pairs;
  if (!count) return 0;
  const uint32_t total = state.sizes[k];
  const body_pack::Layout layout{state.counts[k], total};
  const auto* cache = body_pack::transmit_cache + body_pack::cache_offsets[k];
  // Permute only packets already selected and ready for this release.
  // Matching port stripes gives the byte mover longer UDP segment runs.
  const uint32_t burst = STRIPE_RUN % run == 0 && wave.pairs % STRIPE_RUN == 0
      ? STRIPE_RUN : run;
  const uint32_t per_cycle = burst * wave.count;
  if (packed_tx_shared_payload || packed_tx_wire_refs) {
    // The packed payload depends on the pair, and the envelope on the peer.
    // A warp builds each pair once and fills that pair's distinct ring slots.
    for (uint32_t i=warp;i<wave.pairs;i+=TX_WARPS) {
      const uint32_t index=wave.begin+2*i;
      const auto piece=body_pack::part(layout,index);
      const uint32_t payload=body_pack::wire_payload(piece);
      auto* output=frame.bytes+body_pack::HEADER;
      body_pack::copy_cached(piece,cache,output,lane);
      for (uint32_t k=piece.length+lane;k<payload;k+=32) output[k]=0;
      for (uint32_t j=0;j<wave.count;++j) {
        const uint32_t peer=wave.peers[j];
        uint32_t length=0;
        if (!lane) wave_header(frame,payload,k,index,total,peer,length);
        length=__shfl_sync(0xffffffffu,length,0);
        if (lane<16 && length+lane<((length+15)&~15u)) frame.bytes[length+lane]=0;
        __syncwarp();
        const uint64_t ticket=wave.produced+per_cycle*(i/burst)+j*burst+i%burst;
        // Hold the payload in the last peer's slot. Every reference precedes
        // it in the same release and therefore finishes before it can be reused.
        const uint32_t owner_distance = packed_tx_wire_refs ? (wave.count - 1 - j)*burst : 0;
        store_wave_packet(e,frame,ticket,length,peer,lane,owner_distance,
                          body_port(peer,e.wire.peers[peer].port[1],stripe_sent[peer]+i));
        __syncwarp();
      }
    }
  } else {
    for (uint32_t i=warp;i<count;i+=TX_WARPS) {
      const uint32_t peer_id=wave.peers[(i/burst)%wave.count];
      const uint32_t index=wave.begin+2*((i/per_cycle)*burst+i%burst);
      const auto piece=body_pack::part(layout,index);
      const uint32_t payload=body_pack::wire_payload(piece);
      uint32_t length=0;
      if (!lane) wave_header(frame,payload,k,index,total,peer_id,length);
      length=__shfl_sync(0xffffffffu,length,0);
      auto* output=frame.bytes+body_pack::HEADER;
      body_pack::copy_cached(piece,cache,output,lane);
      for (uint32_t at=piece.length+lane;at<payload;at+=32) output[at]=0;
      if (lane<16 && length+lane<((length+15)&~15u)) frame.bytes[length+lane]=0;
      __syncwarp();
      const uint32_t pair=(i/per_cycle)*burst+i%burst;
      store_wave_packet(e,frame,wave.produced+i,length,peer_id,lane,0,
                        body_port(peer_id,e.wire.peers[peer_id].port[1],stripe_sent[peer_id]+pair));
      __syncwarp();
    }
  }
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x) {
    const uint32_t fragments = transport::count(total);
    const uint32_t next = min(fragments, wave.begin + 2 * wave.pairs);
    for (uint32_t i = 0; i < wave.count; ++i) {
      state.send_next[k][wave.peers[i]] = next;
      stripe_sent[wave.peers[i]] += wave.pairs;  // one datagram per pair, in send order
    }
    tx_peer[k] = (wave.peers[wave.count - 1] + 1) % N;
    body_pack::sent += count;
    ++packed_tx_waves;
    packed_tx_wave_records += count;
    if (packed_tx_wire_refs) packed_tx_reference_records += count - wave.pairs;
    e.produced += count;
    uint32_t finished = 0;
    for (uint32_t peer = 0; peer < N; ++peer)
      if (state.send_next[k][peer] == fragments) finished |= 1u << peer;
    stamp_bulk_send(k, finished);
    __threadfence_system();
    bridge::store_volatile(e.wire.out_head, e.produced);
  }
  __syncthreads();
  return count;
}


__device__ bool native_tx_waves;
__device__ uint64_t native_tx_wave_count, native_tx_wave_records, interior_tx_records;

extern "C" __global__ void tc_term_funded_native_tx_wave() {
  if (!blockIdx.x && !threadIdx.x && !live.who && !live.published) native_tx_waves = true;
}

extern "C" __global__ void tc_term_funded_native_tx_wave_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    out[0] = native_tx_wave_count;
    out[1] = native_tx_wave_records;
    out[2] = interior_tx_records;
  }
}

#include "core_b_mixed_tx_staging_fixture.cuh"

__device__ __noinline__ uint32_t transfer_native_wave(uint32_t k, uint32_t budget,
                                                       transport::Frame& frame, uint32_t peers) {
  auto& endpoint = tx_endpoint();
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr uint32_t MAX_WAVE = 32;
  struct NativeWave { uint64_t produced; uint32_t first, peers[N], peer_count, fragments, candidate_pairs, step, phase[MAX_WAVE], staged[MAX_WAVE]; };
  __shared__ NativeWave wave;
  if (!threadIdx.x) {
    wave.fragments = wave.peer_count = wave.candidate_pairs = 0;
    wave.step = 1;
#if TC_CB_TERM_ARRIVAL_INTERIOR
    if (k < tx_limit() && (body_pack::arrival_codec(k) || !body_pack::from_api(k)) && budget >= STRIPE_RUN) {
      const uint32_t available = tx_sendable(k);
      const uint32_t total = transport::count(state.sizes[k]);
#else
    if (k < tx_limit() && !body_pack::from_api(k) && budget >= STRIPE_RUN) {
      const uint32_t total = transport::count(state.sizes[k]);
      const uint32_t available = tx_sendable(k);
#endif
      bool aligned = true;
      for (uint32_t i = 0; i < N; ++i) {
        const uint32_t peer = (tx_peer[k] + i) % N;
        if (!(peers & (1u << peer)) || (window_credit && (!peer || k >= lease_right[peer]))) continue;
        const uint32_t cursor = state.send_next[k][peer];
        if (cursor == total) continue;
        if (!wave.peer_count) wave.first = cursor;
        aligned &= cursor == wave.first;
        wave.peers[wave.peer_count++] = peer;
      }
      if (aligned && wave.peer_count && wave.first < available) {
        const uint64_t reserved = uint64_t(wave.peer_count) * MAX_WAVE;
        const uint64_t used = endpoint.produced - endpoint.tail_seen;
        if (used + reserved > endpoint.wire.out_capacity)
          endpoint.tail_seen = bridge::load_volatile(endpoint.wire.out_tail);
        const uint64_t pending = endpoint.produced - endpoint.tail_seen;
        const uint32_t free = pending < endpoint.wire.out_capacity
            ? uint32_t(endpoint.wire.out_capacity - pending) : 0;
        const uint32_t per_peer = min(min(MAX_WAVE, min(budget, free) / wave.peer_count), available - wave.first);
        wave.fragments = per_peer - per_peer % STRIPE_RUN;
#if TC_CB_TERM_ARRIVAL_INTERIOR
        const bool regular_interior = body_pack::mixed_interior && !body_pack::fixed(k)
#if TC_CB_TERM_ARRIVAL
             && !arrival::enabled
#endif
             ;
        if ((regular_interior || body_pack::arrival_codec(k)) && !(wave.first&1) && api_source::ready(k)) {
#else
        if (body_pack::mixed_interior && !body_pack::fixed(k) && !(wave.first&1) &&
            api_source::ready(k)
#if TC_CB_TERM_ARRIVAL
            && !arrival::enabled
#endif
            ) {
#endif
          const uint32_t full = state.sizes[k]/transport::FRAGMENT_BYTES;
          if (wave.first < full) wave.candidate_pairs = min(wave.fragments,(full-wave.first)/2);
        }
        wave.produced = endpoint.produced;
      }
    }
  }
  __syncthreads();
  if (!wave.fragments) return 0;
  const uint32_t total = state.sizes[k];
  const auto* body = state.source + state.offsets[k];
  if (wave.candidate_pairs >= STRIPE_RUN) {
    for (uint32_t i=warp; i<wave.candidate_pairs; i+=TX_WARPS) {
      const uint32_t begin=(wave.first+2*i)*transport::FRAGMENT_BYTES;
      uint32_t code=0;
      if (stage_mode && k) {
        const uint32_t pair=wave.first/2+i;
        if (!lane) code=CheckedPairs(stage_codes[stage_offsets[k]+pair]).load(cuda::memory_order_acquire);
        code=__shfl_sync(0xffffffffu,code,0);
        __syncwarp();  // transfer the header lane’s acquire to the payload-copy lanes.
      }
      const uint32_t phase=code ? code-1 : exact_interior_phase(body,k,begin,lane);
      if (!lane) { wave.phase[i]=phase; wave.staged[i]=code; }
    }
    __syncthreads();
    if (!threadIdx.x) {
      uint32_t n=0;
      while (n<wave.candidate_pairs && wave.phase[n]<body_pack::STRIDE) ++n;
      n-=n%STRIPE_RUN;
      if (stage_mode && k) {
        uint32_t hits=0,payloads=0;
        for (uint32_t i=0;i<wave.candidate_pairs;++i) {
          hits+=bool(wave.staged[i]);
          if (i<n) payloads+=bool(wave.staged[i]);
        }
        stage_hits+=hits; stage_misses+=wave.candidate_pairs-hits;
        if (stage_payload) stage_payload_reads+=payloads;
      }
      if (n) { wave.fragments=n; wave.step=2; }
      else if (split_native_stripe && wave.fragments==2*STRIPE_RUN &&
               wave.candidate_pairs>=STRIPE_RUN/2+STRIPE_RUN) {
        // A full native stripe consumes half as many pairs. Preserve cursor and
        // ticket alignment, then let the ordinary next wave recheck the suffix.
        static_assert(STRIPE_RUN%2==0 && MAX_WAVE==2*STRIPE_RUN);
        uint32_t i=STRIPE_RUN/2;
        while (i<STRIPE_RUN/2+STRIPE_RUN && wave.phase[i]<body_pack::STRIDE) ++i;
        if (i==STRIPE_RUN/2+STRIPE_RUN) {
          wave.fragments=STRIPE_RUN;
          ++native_stripe_splits;
        }
      }
    }
    __syncthreads();
  }
  const uint32_t count=wave.peer_count*wave.fragments;
  const bool references = endpoint.wire.flags & TC_WIRE_ATTACH_TX_REFS;
  for (uint32_t offset = warp; offset < wave.fragments; offset += TX_WARPS) {
    const uint32_t fragment = wave.first + wave.step*offset;
    const uint32_t begin = fragment * transport::FRAGMENT_BYTES;
    const uint32_t bytes = min(transport::FRAGMENT_BYTES, total - begin);
    if (wave.step==2 && stage_payload && wave.staged[offset]) {
      const uint32_t slot=stage_offsets[k]+fragment/2;
      const auto* in=reinterpret_cast<const uint16_t*>(stage_payload+uint64_t(slot)*INTERIOR_SLOT_BYTES);
      auto* out=reinterpret_cast<uint16_t*>(frame.bytes+body_pack::HEADER);
      for (uint32_t j=lane;j<body_pack::INTERIOR_PAYLOAD/2;j+=32) out[j]=in[j];
      static_assert(body_pack::INTERIOR_PAYLOAD%2==0 && body_pack::HEADER%2==0);
    } else if (wave.step==2)
      body_pack::interior_pack(body+begin,wave.phase[offset],frame.bytes+body_pack::HEADER,lane);
    else
      for (uint32_t i = lane; i < bytes; i += 32) frame.bytes[body_pack::HEADER + i] = body[begin + i];
    for (uint32_t j = 0; j < wave.peer_count; ++j) {
      const uint32_t peer = wave.peers[j];
      uint32_t length = 0;
      if (!lane) {
        if (wave.step==2) {
          transport::encode_header(frame,body_pack::INTERIOR_PAYLOAD,body_id(k),0,1,peer+1,length);
          body_pack::restore_native_tag(frame,body_pack::INTERIOR_TAG);
          auth::write32(frame.bytes+90,total);
          auth::write32(frame.bytes+94,fragment);
        } else {
          transport::encode_header(frame,total,body_id(k),fragment,1,peer+1,length);
          const uint8_t tag[16] = "TC/batch/v1";
          body_pack::restore_native_tag(frame,tag);
        }
      }
      length = __shfl_sync(0xffffffffu, length, 0);
      if (lane < 16 && length + lane < ((length + 15) & ~15u)) frame.bytes[length + lane] = 0;
      __syncwarp();
      const uint32_t cycle = offset / STRIPE_RUN;
      const uint64_t ticket = wave.produced + cycle * STRIPE_RUN * wave.peer_count
          + j * STRIPE_RUN + offset % STRIPE_RUN;
      const uint32_t owner = references ? (wave.peer_count - 1 - j) * STRIPE_RUN : 0;
      store_wave_packet(endpoint, frame, ticket, length, peer, lane, owner,
                        body_port(peer, endpoint.wire.peers[peer].port[1], stripe_sent[peer] + offset));
      __syncwarp();
    }
  }
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x) {
    const uint32_t fragments = transport::count(total);
    const uint32_t next = wave.first + wave.step*wave.fragments;
    for (uint32_t j = 0; j < wave.peer_count; ++j) {
      state.send_next[k][wave.peers[j]] = next;
      stripe_sent[wave.peers[j]] += wave.fragments;
#if TC_CB_TERM_ARRIVAL_INTERIOR
      if (wave.step==2 && body_pack::arrival_codec(k)) body_pack::arrival_pair_tx[wave.peers[j]] += wave.fragments;
#endif
    }
    tx_peer[k] = (wave.peers[wave.peer_count - 1] + 1) % N;
    ++native_tx_wave_count;
    native_tx_wave_records += count;
    if (wave.step==2) interior_tx_records+=count;
    endpoint.produced += count;
    uint32_t finished = 0;
    for (uint32_t peer = 0; peer < N; ++peer)
      if (state.send_next[k][peer] == fragments) finished |= 1u << peer;
    stamp_bulk_send(k, finished);
    __threadfence_system();
    bridge::store_volatile(endpoint.wire.out_head, endpoint.produced);
  }
  __syncthreads();
  return count;
}

#endif

__device__ void transfer_cooperative(transport::Frame (&frames)[TX_WARPS], uint32_t peers=(1u<<N)-1u) {
  if (live.who || (!detached_bulk && live.error) || !state.source) return;
  auto& e = tx_endpoint();
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __shared__ TxPart parts[TX_WARPS];
  __shared__ uint32_t range, planned;
  if (!threadIdx.x) range = window_credit ? eligible_from(0,tx_limit(),peers) : first_pending_to(tx_limit());
  __syncthreads();
  const uint32_t budget = cooperative_tx_budget;
#if TC_CB_TERM_EXTERNAL_API
  if (body_pack::enabled) {
    check_pairs(range,budget,warp,lane);
  }
#endif
  for (uint32_t sent = 0; sent < budget;) {
#if TC_CB_TERM_EXTERNAL_API
    if (native_tx_waves) {
      const uint32_t wave = transfer_native_wave(range, budget - sent, frames[warp], peers);
      if (wave) { sent += wave; continue; }
    }
    if (packed_tx_wave) {
      const uint32_t wave = transfer_packed_wave(range, budget - sent, frames[warp], peers);
      if (wave) { sent += wave; continue; }
    }
#endif
    if (!threadIdx.x) {
      planned = 0;
      const uint64_t used = e.produced - e.tail_seen;
      if (used + TX_WARPS > e.wire.out_capacity) e.tail_seen = bridge::load_volatile(e.wire.out_tail);
      const uint64_t pending = e.produced - e.tail_seen;
      const uint64_t available = pending < e.wire.out_capacity ? e.wire.out_capacity - pending : 0;
      if (!available) tc_tx_hold(2);  // section 12.11
      const uint32_t limit = min(uint32_t(available < TX_WARPS ? available : TX_WARPS), budget - sent);
      while (limit && range < tx_limit()) {
        const uint32_t fragments = tx_sendable(range);
        while (planned < limit) {
          const uint32_t before = planned;
          const uint32_t first = tx_peer[range];
          for (uint32_t i = 0; i < N && planned < limit; ++i) {
            const uint32_t to = (first + i) % N;
            if (!(peers & (1u << to)) || (window_credit && (!to || range>=lease_right[to]))) continue;
            auto& index = state.send_next[range][to];
            for (uint32_t run = 0; run < cooperative_tx_peer_run && planned < limit && index < fragments; ++run) {
              TxPart part{to,index,0,0};
              uint32_t consumed=1;
#if TC_CB_TERM_EXTERNAL_API
              if (body_pack::enabled && body_pack::from_api(range) && index%2==0) {
                if (index/2>=checked_pair_count(range)) break;
                if (packed_pairs[range][index/2]) {
                  part.packed=true;
                  consumed=min(2u,fragments-index);
                  ++body_pack::sent;
                }
              }
#endif
              part.port=body_port(to,e.wire.peers[to].port[1],stripe_sent[to]++);
              parts[planned++]=part;
              index+=consumed;
              tx_peer[range] = (to + 1) % N;
            }
          }
          if (planned == before) break;
        }
        if (planned) break;
        range=window_credit ? eligible_from(range+1,tx_limit(),peers) : range+1;
      }
    }
    __syncthreads();
    const uint32_t count = planned;
    if (!count) return;
    if (warp < count) {
      auto& part = parts[warp];
      auto& frame = frames[warp];
      const uint32_t total = state.sizes[range];
      const auto* body=state.source+state.offsets[range];
#if TC_CB_TERM_EXTERNAL_API
      if (part.packed) {
        const body_pack::Layout layout{state.counts[range],total};
        const auto piece=body_pack::part(layout,part.index);
        const uint32_t payload=body_pack::wire_payload(piece);
        if (!lane) {
          transport::encode_header(frame,payload,body_id(range),0,1,part.to+1,part.length);
          body_pack::restore_native_tag(frame,body_pack::TAG);
          auth::write32(frame.bytes+90,total);
          auth::write32(frame.bytes+94,part.index);
        }
        auto* output=frame.bytes+body_pack::HEADER;
        if (body_pack::transmit_cache)
          body_pack::copy_cached(piece,body_pack::transmit_cache+body_pack::cache_offsets[range],output,lane);
        else body_pack::copy_packed(layout,piece,body,output,lane);
        for (uint32_t i=piece.length+lane; i<payload; i+=32) output[i]=0;
      } else
#endif
      {
        if (!lane) {
          // The same native headers as scalar transfer, with an independently
          // populated payload for this fragment.
          transport::encode_header(frame, total, body_id(range),
                                   part.index, 1, part.to + 1, part.length);
          const uint8_t tag[16] = "TC/batch/v1";
          for (uint32_t i = 0; i < 16; ++i) frame.bytes[42+i] = tag[i];
        }
        __syncwarp();
        const uint32_t prefix = transport::FRAME_HEADER + transport::HEADER_BYTES;
        const uint32_t bytes = part.length - prefix;
        const auto* payload = body + part.index * transport::FRAGMENT_BYTES;
        for (uint32_t i = lane; i < bytes; i += 32) frame.bytes[prefix+i] = payload[i];
      }
      __syncwarp();
      // Zero the unused bytes of the final 16-byte sector before copying it.
      if (lane < 16 && part.length + lane < ((part.length + 15) & ~15u)) frame.bytes[part.length+lane] = 0;
      __syncwarp();
      auto& record = reinterpret_cast<tc_wire_record*>(e.wire.out_records)[
          (e.produced + warp) & (e.wire.out_capacity - 1)];
      const auto* src = reinterpret_cast<const uint4*>(frame.bytes);
      auto* dst = reinterpret_cast<uint4*>(record.bytes);
      for (uint32_t i = lane; i < (part.length + 15) / 16; i += 32) dst[i] = src[i];
      if (!lane) {
        const auto& peer = e.wire.peers[part.to];
        record.length = part.length; record.lane = 1; record.pad0 = 0;
        record.addr = peer.addr; record.port = part.port; record.pad1 = 0;
      }
      __threadfence_system();
    }
    __syncthreads();
    if (!threadIdx.x) {
      e.produced += count;
      uint32_t finished = 0;
      const uint32_t fragments = transport::count(state.sizes[range]);
      for (uint32_t to = 0; to < N; ++to)
        if (state.send_next[range][to] == fragments) finished |= 1u << to;
      stamp_bulk_send(range, finished);
      __threadfence_system();
      bridge::store_volatile(e.wire.out_head, e.produced);
    }
    sent += count;
  }
}

#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_API_GRID_RX
extern "C" __global__ void tc_term_bulk_attach(const tc_wire_attach* wire) {
  if (threadIdx.x || blockIdx.x) return;
  if (live.who || live.published || !api_source::grid_rx_enabled || !cooperative_tx_budget ||
      !api_source::early_fanout ||
      !state.local_delivery || !wire->out_head || wire->out_head==endpoints[0].wire.out_head ||
      !(wire->flags & TC_WIRE_ATTACH_TX_REFS)) { live.error=95; return; }
  bulk_endpoint.wire=*wire;
  detached_bulk=true;
}
__device__ uint32_t bulk_majority_peers;
__device__ uint64_t bulk_cohort_records[3], bulk_cohort_borrows;

extern "C" __global__ void tc_term_bulk_cohort_select(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  constexpr uint32_t followers = (1u << N) - 2;
  if (detached_bulk && window_credit && !live.published && !bulk_leases &&
      term_fixed_authority(members)) {
    unsigned best = N;
    uint64_t best_weight = 0;
    for (uint32_t mask = 2; mask < followers; mask += 2) {
      uint64_t weight = 0;
      bool active = true;
      for (uint32_t peer=1; peer<N; ++peer) if (mask & (1u<<peer)) {
        active &= members.weights[peer] != 0;
        weight += members.weights[peer];
      }
      const unsigned size = __popc(mask);
      if (active && weight >= members.quorum && (size < best || (size == best && weight > best_weight))) {
        bulk_majority_peers = mask;
        best = size;
        best_weight = weight;
      }
    }
  }
  out[0] = bulk_majority_peers;
}

extern "C" __global__ void tc_term_bulk_cohort_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = bulk_majority_peers;
  out[1] = bulk_cohort_records[1];
  out[2] = bulk_cohort_records[2];
  out[3] = bulk_cohort_borrows;
}

// Loss and repair: the cohort follows acknowledgements. A follower whose
// verified PREPARE shares trail the published edge by more than two flight
// windows is lagging; a cohort containing one is replaced by the smallest set of
// non-lagging followers that reaches quorum together with the leader's own
// weight. Lagging followers keep the residual third of the turns.
TC_FN void choose_cohort() {
  constexpr uint32_t followers = (1u << N) - 2;
  const uint32_t edge = snapshot_published;
  uint32_t lagging = 0;
  for (uint32_t peer = 1; peer < N; ++peer) {
    const uint32_t tip = *reinterpret_cast<volatile uint32_t*>(&recovery::ack_tip[peer]);
    if (edge > tip + 2 * flight_limit) lagging |= 1u << peer;
  }
  if (!(bulk_majority_peers & lagging)) return;
  uint32_t chosen = 0, best = N;
  uint64_t best_weight = 0;
  for (uint32_t mask = 2; mask <= followers; mask += 2) {
    if (mask & lagging) continue;
    uint64_t weight = members.weights[0];
    for (uint32_t peer = 1; peer < N; ++peer) if (mask & (1u << peer)) weight += members.weights[peer];
    const uint32_t size = __popc(mask);
    if (weight >= members.quorum && (size < best || (size == best && weight > best_weight))) {
      chosen = mask; best = size; best_weight = weight;
    }
  }
  if (chosen && chosen != bulk_majority_peers) {
    bulk_majority_peers = chosen;
    ++recovery::cohort_changes;
  }
}

#if TC_CB_TERM_MIXED_SPAN_TX
namespace span_tx { TC_FN void plan(uint32_t peers,uint32_t cohort); }
__device__ __forceinline__ void bulk_transfer_turn(bool span_plan=false) {
#else
__device__ __forceinline__ void bulk_transfer_turn() {
#endif
  constexpr uint32_t all_peers = (1u << N) - 1;
  __shared__ transport::Frame frames[TX_WARPS];
  __shared__ uint32_t peers, cohort;
  uint64_t previous = 0;
  if (!threadIdx.x) {
    peers = all_peers; cohort = 0;
    const uint64_t limits=atomicAdd(&owner_limits,0ull);
    __threadfence();
    snapshot_cap=uint32_t(limits);
    snapshot_published=uint32_t(limits>>32);
    if (window_credit) {
      for (unsigned peer=1;peer<N;++peer) {
        lease_right[peer]=atomicAdd(&granted_right[peer],0u);
        if (lease_right[peer]<snapshot_cap && first_peer[peer]>=lease_right[peer]) ++credit_blocked[peer];
      }
    }
    const uint32_t floor=atomicExch(&rewind_floor, uint32_t(RING_NONE(MAX_RANGES)));
    // A request always names an already-published range inside the monotonically
    // advancing ordinary cap. Only this worker changes the transmit cursor.
#if TC_CB_TERM_MIXED_BULK_LEASE
    uint32_t rewind_limit=snapshot_cap;
    if (arrival::mixed_enabled) {
      // Acquire an announced phase before inspecting the individual peer slots.
      if (floor<RING_NONE(MAX_RANGES)) __threadfence();
      mixed_bulk_high=mixed_bulk_lease::rewind_limit(mixed_bulk_high,snapshot_cap);
      // A real WANT follows DONE and thus names a previously leased immutable
      // range. Reset just its cursor, even under a stale current data lease.
      // transfer_cooperative still cannot read or emit beyond snapshot_cap.
      rewind_limit=mixed_bulk_high;
    }
    for (uint32_t k=floor;k<rewind_limit;++k) for (unsigned peer=1;peer<N;++peer)
#else
    for (uint32_t k=floor;k<snapshot_cap;++k) for (unsigned peer=1;peer<N;++peer)
#endif
      if (atomicCAS(&bulk_phase[k][peer], BULK_REQUESTED, BULK_ACTIVE)==BULK_REQUESTED) {
#if TC_CB_TERM_MIXED_BULK_LEASE
        if (arrival::mixed_enabled && k>=snapshot_cap) ++mixed_stale_rewinds;
#endif
#if TC_CB_TERM_MIXED_EXTENT_REPAIR
        if (mixed_extent::enabled) {
          auto& row=mixed_extent::by_range[k][peer];
          const uint32_t cursor=state.send_next[k][peer];
          if (row.rewinds) row.completed_replay_bytes+=
              min(uint64_t(state.sizes[k]),uint64_t(cursor)*transport::FRAGMENT_BYTES);
          ++row.rewinds; row.last_rewind_from=cursor;
        }
#endif
        FRAG_TRACE(body_id(k),state.send_next[k][peer],0,peer,frag_trace::REWIND);
        state.send_next[k][peer]=0;
        if (window_credit) first_peer[peer]=min(first_peer[peer],k);
        state.first_unsent=min(state.first_unsent,k);
        ++bulk_rewinds;
      }
    if (bulk_majority_peers) {
      if (recovery::adaptive_cohort) choose_cohort();
      cohort = bulk_leases % 3 == 2 ? 2 : 1;
      peers = cohort == 1 ? bulk_majority_peers : (all_peers & ~bulk_majority_peers & ~1u);
      if (eligible_from(0,snapshot_cap,peers) == snapshot_cap) {
        peers = all_peers;
        ++bulk_cohort_borrows;
      }
      previous = bulk_endpoint.produced;
    }
    ++bulk_leases;
  }
  __syncthreads();
#if TC_CB_TERM_MIXED_SPAN_TX
  if (span_plan) {
    if (!threadIdx.x) span_tx::plan(peers,cohort);
    return;
  }
#endif
  transfer_cooperative(frames,peers);
  if (bulk_majority_peers) {
    __syncthreads();
    if (!threadIdx.x) bulk_cohort_records[cohort] += bulk_endpoint.produced - previous;
  }
}
#if TC_CB_TERM_MIXED_SPAN_TX
#include "core_b_mixed_span_tx.cuh"
#endif
extern "C" __global__ void tc_term_bulk_turn() {
  if (!detached_bulk || blockIdx.x || blockDim.x!=32*TX_WARPS) return;
  bulk_transfer_turn();
}

extern "C" __global__ void tc_term_bulk_drain(uint32_t turns) {
  if (!detached_bulk || blockIdx.x || blockDim.x!=32*TX_WARPS ||
      (turns!=4 && turns!=8 && turns!=12)) return;
#pragma unroll 1
  for (uint32_t turn=0;turn<turns;++turn) {
    bulk_transfer_turn();
    // Release the turn-local shared frame and cohort scratch before its reuse.
    __syncthreads();
  }
}

#if TC_CB_TERM_MIXED_BULK_LEASE
extern "C" __global__ void tc_term_mixed_bulk_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=detached_bulk && arrival::mixed_enabled && arrival::ingress_root && arrival::close_mode;
  out[1]=mixed_bulk_high;
  out[2]=snapshot_cap;
  out[3]=mixed_stale_rewinds;
}
#endif
extern "C" __global__ void tc_term_bulk_stats(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  out[0]=bulk_endpoint.produced; out[1]=bridge::load_volatile(bulk_endpoint.wire.out_tail);
  out[2]=bulk_leases; out[3]=bulk_rewinds;
}
#endif
} // namespace funded
