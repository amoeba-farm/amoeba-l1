// Included after the funded scalar receiver. The owner keeps the same cached
// assembly generation and retires the same lane cursor in either receive mode.

TC_FN batch::Entry* ongoing_body() {
  const uint32_t k=state.receive_hint;
  if (k>=open_count() || !range_ring::writable(k) || state.verified_at[k] || lookup.slot>=batch::WIRE_SLOTS_ ||
      (state.reserve_gap && !gap_admits(state.gap_floor,batch::WIRE_SLOTS_,k))) return nullptr;
  auto& entry=batch::tc_wire[live.who][lookup.slot];
  if (entry.state!=batch::W_PART || entry.generation!=lookup.generation || entry.source!=0 ||
      entry.total!=state.sizes[k] || !equal(entry.id,body_id(k),32)) return nullptr;
  return &entry;
}

TC_FN bool next_body_fragment(transport::Frame& frame, uint32_t length, uint32_t index,
                             const batch::Entry& entry) {
  const uint8_t body[16]="TC/batch/v1", native[16]="TC/fragment/v1";
  if (!equal(frame.bytes+42,body,sizeof(body))) return false;
  for (uint32_t i=0; i<sizeof(native); ++i) frame.bytes[42+i]=native[i];
  transport::Fragment fragment{};
  return transport::decode(frame,length,1,live.who+1,fragment) && fragment.index==index &&
         fragment.total==entry.total && fragment.length==batch::WIRE_FRAME &&
         equal(fragment.id,entry.id,32) && !(entry.present[index/64] & (uint64_t(1)<<(index%64)));
}

TC_FN void copy_body_fragment(batch::Entry& entry, const transport::Frame& frame, uint32_t index,
                             uint32_t lane) {
  static_assert(batch::WIRE_FRAME%alignof(uint32_t)==0 && offsetof(batch::Entry,body)%alignof(uint32_t)==0);
  constexpr uint32_t header=transport::FRAME_HEADER+transport::HEADER_BYTES;
  const auto* payload=frame.bytes+header;
  auto* target=reinterpret_cast<uint32_t*>(entry.data()+index*batch::WIRE_FRAME);
  for (uint32_t i=lane; i<batch::WIRE_FRAME/4; i+=32) target[i]=auth::read32(payload+4*i);
}

#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_NATIVE_RX
#include "core_b_mixed_raw_rx_fixture.cuh"
#endif

template<uint32_t Warps> __device__ void receive_body_cooperative(transport::Frame (&frames)[Warps]) {
  __shared__ batch::Entry* entry;
  __shared__ uint32_t remaining, planned, chosen, first_index;
  __shared__ uint32_t fresh[Warps];
#if TC_CB_TERM_EXTERNAL_API
#if TC_CB_TERM_TAP1_RX
  __shared__ tap1_rx::Slot* tap_slot;
#endif
  __shared__ body_pack::Part packed[Warps];
  __shared__ uint32_t stride;
#endif
  const auto& wire=endpoints[live.who].wire;
  const auto& peer=wire.peers[0];
  const uint64_t capacity=wire.in_capacity[1];
  const auto* records=reinterpret_cast<const tc_wire_record*>(wire.in_records[1]);
  constexpr uint32_t full=transport::FRAME_HEADER+transport::HEADER_BYTES+batch::WIRE_FRAME;
  uint64_t started=0, visible_at_start=0, fast_in_turn=0, first_taken=0;
  if (!threadIdx.x) {
    remaining=0;
    if (!live.error && state.reserve_gap &&
        !gap_reclaim(state,batch::tc_wire[live.who],batch::WIRE_SLOTS_,live.released)) live.error=61;
    if (!live.error) {
      const uint64_t visible=bridge::load_volatile(wire.in_head[1])-state.taken;
      if (visible>capacity) live.error=29;
      else if (visible) {
        started=measure_body_rx(visible,RX_BUDGET);
        visible_at_start=visible; first_taken=state.taken;
        remaining=uint32_t(min(visible,uint64_t(RX_BUDGET)));
        __threadfence();
      }
    }
  }
  __syncthreads();
  if (!remaining) return;

  const uint32_t warp=threadIdx.x/32, lane=threadIdx.x%32;
  while (remaining) {
#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_NATIVE_RX
    if (mixed_raw_width && !body_pack::enabled) {
      const uint32_t consumed = mixed_raw_wave(frames,records,capacity,remaining);
      if (consumed) {
        if (!threadIdx.x) {
          state.taken += consumed;
          fast_in_turn += consumed;
          remaining -= consumed;
        }
        __syncthreads();
        continue;
      }
    }
#endif
    if (!threadIdx.x) {
      entry=ongoing_body();
      planned=0;
#if TC_CB_TERM_EXTERNAL_API
      stride=1;
#endif
      if (entry) {
        const uint32_t total=batch::wire_frames(entry->total);
        // After a hole, population and wire index differ. This header is
        // only a candidate. Each warp validates its index, envelope and
        // presence bits before any bytes or bookkeeping can change.
        first_index=entry->received;
        if (state.warp_after_hole) {
          const auto* head=records+(state.taken&(capacity-1));
          if (__ldcg(&head->length)>=transport::FRAME_HEADER+transport::HEADER_BYTES) {
            // The little-endian index spans two aligned words. Use the same
            // cache-global policy as the complete mapped-ring frame load.
            static_assert(offsetof(tc_wire_record,bytes)%alignof(uint32_t)==0);
            const auto* words=reinterpret_cast<const uint32_t*>(head->bytes+92);
            first_index=(__ldcg(words)>>16) | (__ldcg(words+1)<<16);
          }
        }
#if TC_CB_TERM_EXTERNAL_API
        if (body_pack::enabled && !(first_index%2) && (body_pack::fixed(state.receive_hint) || body_pack::mixed_interior)) {
          const auto* head=records+(state.taken&(capacity-1));
          if (__ldcg(&head->length)<full) stride=2;
        }
        if (entry->received && entry->received+stride<total)
          planned=min(min(Warps,remaining),(total-entry->received-1)/stride);
#else
        // Scalar receive owns allocation and terminal validation. A wave
        // can fill consecutive indexes while leaving terminal validation scalar.
        if (entry->received && entry->received+1<total)
          planned=min(min(Warps,remaining),total-entry->received-1);
#endif
        if (state.warp_after_hole) {
#if TC_CB_TERM_EXTERNAL_API
          const uint32_t width=stride;
#else
          constexpr uint32_t width=1;
#endif
          planned=first_index<total ? min(planned,(total-first_index)/width) : 0;
        }
      }
    }
    __syncthreads();
#if TC_CB_TERM_EXTERNAL_API
    const uint32_t raw_slots=stride;
#else
    constexpr uint32_t raw_slots=1;
#endif
    if (warp<planned) {
      const auto* slot=records+((state.taken+warp)&(capacity-1));
      const auto h=__ldcg(reinterpret_cast<const uint4*>(slot));
      const bool size_ok=raw_slots==1 ? h.x==full : h.x>transport::FRAME_HEADER+transport::HEADER_BYTES && h.x<full;
      const bool allowed=size_ok && (h.y&0xffff)==1 && (peer.flags&TC_WIRE_PEER_PRESENT) &&
          peer.addr==h.z && peer.src_port[1]==(h.w&0xffff);
      auto& frame=frames[warp];
      if (allowed) {
        auto* dst=reinterpret_cast<uint4*>(frame.bytes);
        const auto* src=reinterpret_cast<const uint4*>(slot->bytes);
        for (uint32_t i=lane; i<(h.x+15)/16; i+=32) dst[i]=__ldcg(src+i);
      }
      __syncwarp();
      if (!lane) {
        const uint32_t index=first_index+raw_slots*warp;
#if TC_CB_TERM_EXTERNAL_API
        if (raw_slots==2) {
          const body_pack::Layout layout{state.counts[state.receive_hint],entry->total};
          fresh[warp]=allowed && equal(frame.bytes+58,entry->id,32) &&
                      !(entry->present[index/64] & (uint64_t(3)<<(index%64))) &&
                      (body_pack::fixed(state.receive_hint) ? body_pack::decode(frame,h.x,layout,index,packed[warp]) :
                       body_pack::interior_decode(frame,h.x,layout,index,packed[warp]));
        } else
#endif
        fresh[warp]=allowed && next_body_fragment(frame,h.x,index,*entry);
      }
#if TC_CB_TERM_EXTERNAL_API
      if (raw_slots==2 && allowed && (frame.bytes[body_pack::HEADER]==body_pack::PADDED_VERSION ||
          frame.bytes[body_pack::HEADER]==body_pack::INTERIOR_MARK)) {
        __syncwarp();
        if (fresh[warp] && !__all_sync(0xffffffffu,body_pack::zero_padding(frame,packed[warp],h.x,lane,32)) && !lane)
          fresh[warp]=0;
      }
#endif
    }
    __syncthreads();
    if (!threadIdx.x) {
      uint32_t count=0;
      while (count<planned && fresh[count]) ++count;
      chosen=count;
#if TC_CB_TERM_TAP1_RX
      tap_slot=nullptr;
      if (tap1_rx::pool && chosen && raw_slots==2 && body_pack::vector_receive && body_pack::fixed(state.receive_hint)) {
        const body_pack::Layout layout{state.counts[state.receive_hint],entry->total};
        if ((first_index+2*(chosen-1))*body_pack::FRAME>=layout.head())
          tap_slot=tap1_rx::begin_wave(lookup.slot,state.receive_hint,*entry);
      }
#endif
    }
    __syncthreads();
    if (warp<chosen) {
      const uint32_t index=first_index+raw_slots*warp;
#if TC_CB_TERM_EXTERNAL_API
      if (raw_slots==2) {
        const body_pack::Layout layout{state.counts[state.receive_hint],entry->total};
        const auto* input=frames[warp].bytes+body_pack::HEADER;
        auto* output=entry->data()+index*batch::WIRE_FRAME;
#if TC_CB_TERM_TAP1_RX
        if (tap_slot && packed[warp].start>=layout.head())
          tap1_rx::retain(packed[warp],input,tap1_rx::tape(lookup.slot),lane);
        else
#endif
        if (!body_pack::fixed(state.receive_hint)) body_pack::interior_unpack(input,output,lane,32);
        else if (body_pack::vector_receive) body_pack::unpack_vector(layout,packed[warp],input,output,lane);
        else body_pack::unpack(layout,packed[warp],input,output,lane,32);
      } else
#endif
      copy_body_fragment(*entry,frames[warp],index,lane);
    }
    __syncthreads();

    if (!threadIdx.x) {
      if (chosen) {
        const uint32_t fragments=chosen*raw_slots;
        const uint32_t end=first_index+fragments;
#if TC_CB_TERM_TAP1_RX
        if (tap_slot) {
          const uint32_t head=body_pack::Layout{state.counts[state.receive_hint],entry->total}.head();
          // Pair bases are even, so these two bits always share a word.
          uint32_t newly_deferred=0;
          for (uint32_t h=first_index;h<end;h+=2) if (h*body_pack::FRAME>=head) {
            tap_slot->deferred[h/32]|=3u<<(h%32);
            newly_deferred+=2;
          }
          tap1_rx::deferred_halves+=newly_deferred;
        }
#endif
        for (uint32_t i=first_index; i<end; ++i) entry->present[i/64] |= uint64_t(1)<<(i%64);
#if TC_CB_TERM_FRAG_TRACE
        if (frag_trace::on) for (uint32_t i=first_index;i<end;++i)
          frag_trace::put_key(frag_trace::key(entry->id),i,0,live.who,frag_trace::RX_PLACED_RAW);
#endif
        if (word_repair::watched(state.receive_hint)) for (uint32_t i=first_index;i<end;++i) {
          word_repair::record(state.receive_hint,live.who,raw_slots==2 ? word_repair::PACKED_RX : word_repair::RAW_RX,i);
          if (raw_slots==1) word_repair::record(state.receive_hint,live.who,word_repair::FILLED,i);
        }
        entry->received+=fragments;
        auto& touch=batch::tc_wire_lane[live.who].touch;
        touch+=fragments;
        entry->touched=touch;
        batch::wstats(live.who).frames+=fragments;
        state.frames+=chosen;
        body_rx_fast+=chosen;
#if TC_CB_TERM_EXTERNAL_API
        if (raw_slots==2) body_pack::received+=chosen;
#endif
        fast_in_turn+=chosen;
      } else {
        const uint64_t scalar_at=now_ns();
        const bool ok=receive_frame(records+(state.taken&(capacity-1)));
        scalar_body_rx(scalar_at);
        if (!ok) { frag_trace_refused(records+(state.taken&(capacity-1))); rx_tolerate(); }
      }
      const uint32_t consumed=max(chosen,1u);
      state.taken+=consumed;
      // Retire the consumed prefix so verification, votes and repair can
      // advance during a long scalar run. The remaining ring slots stay pinned.
      const bool sliced = body_rx_scalar_limit && rxd_turn_scalar >= body_rx_scalar_limit &&
                          remaining > consumed;
      body_rx_scalar_slices += sliced;
      remaining=live.error || sliced ? 0 : remaining-consumed;
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    __threadfence_system();
    bridge::store_volatile(wire.in_tail[1],state.taken);
    finish_body_rx(started,visible_at_start,state.taken-first_taken,fast_in_turn);
  }
}
