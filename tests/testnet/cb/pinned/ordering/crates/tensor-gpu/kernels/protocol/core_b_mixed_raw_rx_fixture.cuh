// Called by all threads of the existing follower body receive CTA. Only the
// terminal scalar frame may change W_PART into W_DONE. The per-range verified
// flag is published after the signed orders root and canonical native extent match.
#include "core_b_mixed_rx_prefix.h"
TC_FN batch::Entry* mixed_native_partial() {
  if (lookup.slot >= batch::WIRE_SLOTS_) return nullptr;
  auto& e = batch::tc_wire[live.who][lookup.slot];
  if (e.state != batch::W_PART || e.generation != lookup.generation || e.source != 0) return nullptr;
  const uint32_t k = auth::read32(e.id);
  if (k>=open_count() || !range_ring::writable(k) || !arrival::mixed(k) || state.verified_at[k] || e.total <= batch::BODY_HEAD ||
      e.total > arrival::byte_caps[k] || !equal(e.id,body_id(k),32)) return nullptr;
  if (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k)) return nullptr;
  return &e;
}

TC_FN mixed_rx_prefix::Piece classify_mixed_native(transport::Frame& frame, uint32_t length,
                                                   const batch::Entry* partial) {
  using namespace mixed_rx_prefix;
  const Piece fallback{0,0,FALLBACK};
  const uint8_t batch_tag[16] = "TC/batch/v1", native_tag[16] = "TC/fragment/v1";
  if (!equal(frame.bytes+42,batch_tag,16)) return fallback;
  for (uint32_t i=0; i<16; ++i) frame.bytes[42+i] = native_tag[i];
  transport::Fragment f{};
  if (!transport::decode(frame,length,1,live.who+1,f)) return fallback;
  const uint32_t k = auth::read32(f.id);
  if (k>=open_count() || !range_ring::writable(k) || !arrival::mixed(k) || !equal(f.id,body_id(k),32))
    return fallback;
  if (state.verified_at[k] && f.total == state.sizes[k]) return {k,f.index,VERIFIED};
  if (!partial || f.total != partial->total || k != auth::read32(partial->id)) return fallback;
  if (partial->present[f.index/64] & (uint64_t(1) << (f.index%64))) return {k,f.index,PRESENT};
  if (f.length == batch::WIRE_FRAME) return {k,f.index,COPY};
  return fallback;
}

#if TC_CB_TERM_ARRIVAL_INTERIOR
TC_FN mixed_rx_prefix::Piece classify_arrival_pair(transport::Frame& frame, uint32_t length,
                                                   const batch::Entry* partial) {
  using namespace mixed_rx_prefix;
  const Piece fallback{0,0,FALLBACK};
  const auto* b=frame.bytes;
  const uint32_t k=auth::read32(b+58), total=auth::read32(b+90), index=auth::read32(b+94);
  body_pack::Part piece{};
  if (k>=open_count() || !range_ring::writable(k) || !body_pack::arrival_codec(k) ||
      total<=batch::BODY_HEAD || total>arrival::byte_caps[k] || !equal(b+58,body_id(k),32) ||
      !body_pack::interior_decode(frame,length,{0,total},index,piece) ||
      !body_pack::zero_padding(frame,piece,length,0,1)) return fallback;
  if (state.verified_at[k]) return total==state.sizes[k] ? Piece{k,index,VERIFIED} : fallback;
  if (!partial || partial->total!=total || auth::read32(partial->id)!=k) return fallback;
  // decode requires an even index. Its two halves always share a validity word.
  const uint32_t mask=(partial->present[index/64]>>(index%64))&3u;
  if (!mask) return {k,index,COPY};
  if (mask==3) return {k,index,PRESENT};
  return fallback;
}
#endif

template<uint32_t W> __device__ uint32_t mixed_raw_wave(
    transport::Frame (&frames)[W], const tc_wire_record* records, uint64_t capacity, uint32_t available) {
  using namespace mixed_rx_prefix;
  __shared__ batch::Entry* partial;
  __shared__ uint32_t chosen;
  __shared__ Piece prefix[W];
  constexpr unsigned header = transport::FRAME_HEADER + transport::HEADER_BYTES;
#if TC_CB_TERM_ARRIVAL_INTERIOR
  __shared__ bool pair;
  if (!threadIdx.x) {
    partial=mixed_native_partial();
    pair=body_pack::arrival_interior &&
         __ldcg(&records[state.taken & (capacity-1)].length)==header+body_pack::INTERIOR_PAYLOAD;
  }
#else
  constexpr bool pair=false;
  if (!threadIdx.x) partial=mixed_native_partial();
#endif
  __syncthreads();
  constexpr unsigned head_words = (header + sizeof(uint4) - 1) / sizeof(uint4);
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned count = min(mixed_raw_width, min(W, available));
  if (warp < count) {
    const auto* slot = records + ((state.taken + warp) & (capacity - 1));
    const auto h = __ldcg(reinterpret_cast<const uint4*>(slot));
    const auto& peer = endpoints[live.who].wire.peers[0];
    const bool allowed = (pair ? h.x==header+body_pack::INTERIOR_PAYLOAD :
                                  h.x>header && h.x<=header+batch::WIRE_FRAME) &&
        (h.y & 0xffff) == 1 && (peer.flags & TC_WIRE_PEER_PRESENT) &&
        peer.addr == h.z && peer.src_port[1] == (h.w & 0xffff);
    auto& frame = frames[warp];
    if (allowed && lane < head_words) {
      auto* dst = reinterpret_cast<uint4*>(frame.bytes);
      const auto* src = reinterpret_cast<const uint4*>(slot->bytes);
      dst[lane] = __ldcg(src + lane);
    }
#if TC_CB_TERM_ARRIVAL_INTERIOR
    if (allowed && pair) {
      // Every pair retains at least ten complete 114-byte projections. The zero
      // pad validated by the ordinary codec lies in these last two aligned words.
      constexpr unsigned lo=(header+2+(body_pack::PAIR/body_pack::STRIDE)*body_pack::RETAINED)/sizeof(uint4);
      constexpr unsigned hi=(header+body_pack::INTERIOR_PAYLOAD+sizeof(uint4)-1)/sizeof(uint4);
      if (lo+lane<hi) reinterpret_cast<uint4*>(frame.bytes)[lo+lane]=
          __ldcg(reinterpret_cast<const uint4*>(slot->bytes)+lo+lane);
    }
#endif
    __syncwarp();
    if (!lane) {
      if (!allowed) prefix[warp]={0,0,FALLBACK};
#if TC_CB_TERM_ARRIVAL_INTERIOR
      else if (pair) prefix[warp]=classify_arrival_pair(frame,h.x,partial);
#endif
      else prefix[warp]=classify_mixed_native(frame,h.x,partial);
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    const uint32_t missing = partial ? batch::wire_frames(partial->total) - partial->received : 0;
    // A pair that would complete the slot is left at the ring head for frame_take.
    chosen = take(prefix,count,pair ? (missing+1)/2 : missing);
  }
  __syncthreads();
  if (warp < chosen && prefix[warp].action == COPY) {
    const auto* slot = records + ((state.taken + warp) & (capacity - 1));
    auto* dst = reinterpret_cast<uint4*>(frames[warp].bytes);
    const auto* src = reinterpret_cast<const uint4*>(slot->bytes);
    const unsigned words = (header+(pair ? body_pack::INTERIOR_PAYLOAD : batch::WIRE_FRAME)+sizeof(uint4)-1)/sizeof(uint4);
    for (uint32_t i=head_words+lane; i<words; i+=32) dst[i]=__ldcg(src+i);
    __syncwarp();
#if TC_CB_TERM_ARRIVAL_INTERIOR
    if (pair) body_pack::interior_unpack(frames[warp].bytes+header,
        partial->data()+prefix[warp].index*batch::WIRE_FRAME,lane,32);
    else
#endif
    copy_body_fragment(*partial,frames[warp],prefix[warp].index,lane);
  }
  __syncthreads();
  if (!threadIdx.x && chosen) {
    uint32_t copied=0, present=0, verified=0;
    for (uint32_t i=0; i<chosen; ++i) {
      const auto p = prefix[i];
      const bool traced = word_repair::watched(p.range);
      const bool raw = traced && !pair;
      // Use the scalar trace's exact extent-aware presence check. A
      // provisional slot can accept a fragment before it matches that extent.
      const bool before = raw && word_repair::present(p.range, p.index);
      if (raw) word_repair::record(p.range, live.who, word_repair::RAW_RX, p.index);
      if (traced && pair) {
        word_repair::record(p.range, live.who, word_repair::PACKED_RX, p.index);
        word_repair::record(p.range, live.who, word_repair::PACKED_RX, p.index + 1);
      }
      if (p.action == COPY) {
        partial->present[p.index/64] |= uint64_t(pair ? 3 : 1) << (p.index%64);
        ++copied;
      } else if (p.action == PRESENT) ++present;
      else ++verified;
#if TC_CB_TERM_FRAG_TRACE
      if (frag_trace::on) for (uint32_t j=0;j<(pair ? 2u : 1u);++j)
        frag_trace::put_key(frag_trace::key(body_id(p.range)),p.index+j,0,live.who,
                            p.action==COPY ? frag_trace::RX_PLACED_MIXED :
                            p.action==PRESENT ? frag_trace::RX_DUP : frag_trace::RX_LATE);
#endif
      if (raw) word_repair::record(p.range, live.who, before ? word_repair::DUPLICATE :
          word_repair::present(p.range, p.index) ? word_repair::FILLED : word_repair::REFUSED,
          p.index);
    }
    if (copied) {
      const uint32_t halves=pair ? 2*copied : copied;
      partial->received += halves;
      auto& touch = batch::tc_wire_lane[live.who].touch;
      touch += halves;
      partial->touched = touch;
      batch::wstats(live.who).frames += halves;
    }
    batch::wstats(live.who).frames_dup += pair ? 2*present : present;
#if TC_CB_TERM_ARRIVAL_INTERIOR
    if (pair) body_pack::arrival_pair_fast+=chosen;
    else
#endif
    {
      mixed_raw_counts[0] += copied;
      mixed_raw_counts[1] += present;
      mixed_raw_counts[2] += verified;
    }
    state.receive_hint = prefix[chosen-1].range;
    state.frames += chosen;
    body_rx_fast += chosen;
  }
  __syncthreads();
  return chosen;
}
