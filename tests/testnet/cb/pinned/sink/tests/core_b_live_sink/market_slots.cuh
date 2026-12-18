// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: tc_live_sink_set_market and the TC_CB_100K_SCALE market slot kernels (bind, init, dehydrate,
// hydrate, select).

extern "C" __global__ void tc_live_sink_set_market(uint32_t market_id, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.queue && !local.rows) {
    invalidate_checked_book();
    MARKET = market_id;
  }
  if (out) out[0] = MARKET;
}

#if TC_CB_100K_SCALE
extern "C" __global__ void tc_live_sink_bind_genesis(void* genesis_ptr, uint64_t bytes, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  const uint64_t gen_need = sizeof(auth::Genesis<runtime::ROOTS>);
  const uint64_t st_need = sizeof(XT::State);
  if (!genesis_ptr) { out[0] = gen_need; out[1] = st_need; return; }
  out[0] = 0;
  if (local.queue || validator.genesis_ptr || bytes != gen_need || !cmp::aligned_ptr(genesis_ptr) || storage_used(genesis_ptr,bytes)) return;
  validator.genesis_ptr = static_cast<auth::Genesis<runtime::ROOTS>*>(genesis_ptr);
  out[0] = 1;
}

extern "C" __global__ void tc_live_sink_bind_market_state(uint32_t slot, uint32_t market_id,
                                                          void* state_ptr, uint64_t bytes, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 0;
  if (slot >= MAX_MARKETS || !state_ptr || bytes != sizeof(XT::State) ||
      (reinterpret_cast<uint64_t>(state_ptr) & 15) || market_slots[slot].committed_state || market_slots[slot].paged || storage_used(state_ptr,bytes)) return;
  invalidate_checked_book();
  auto* st = static_cast<XT::State*>(state_ptr);
  market_slots[slot].committed_state = st;
  market_slots[slot].market_id = market_id;
  market_slots[slot].resident_hot=NIL;
  if (slot == 0 && !local.queue) {
    validator.stream_candidate_ptr = st;
    active_market_slot = 0;
    MARKET = market_id;
  }
  out[0] = 1;
}

static __device__ __noinline__ bool switch_market_slot(uint32_t slot,parallel::GridGroup g) {
  return page_market(slot,g);
}

extern "C" __global__ void tc_live_sink_init_market(uint32_t slot, uint32_t market_id,
                                                    const uint8_t* expected, const uint64_t* economics, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
#if TC_MARKET_TRANSFER
  // This fixture only accepts collateral, with no signed opening or registry for an additional market.
  // The funded service loads each market into its own module through tc_live_sink_init/check_opening.
  return;
#endif
#if TC_SPOT || TC_UNIFIED
  // A spot build loads its one market through tc_live_sink_init/check_opening (spot economics); this fixture's
  // additional markets are futures markets' collateral rows. A unified build's markets are the engine's sections
  // (contract 14.2: the opening's, or a LIST import).
  (void)slot; (void)market_id; (void)expected; (void)economics;
  return;
#else
  if (!local.queue || slot >= MAX_MARKETS || !validator.genesis_ptr || !expected || !economics) return;
  auto& ms = market_slots[slot];
  if (ms.market_id!=market_id || (!ms.committed_state && !ms.paged) || ms.active) return;
  settle::Terms terms{}; terms.lo_value = economics[0]; terms.value_per_tick = economics[1]; terms.k = economics[2];
  if (!settle::terms_valid(terms)) return;
  uint64_t total = 0;
  for (uint32_t i = 0; i < runtime::ROOTS; ++i) {
    if (economics[3 + i] > CO_TOTAL_MAX - total) return;
    total += economics[3 + i];
  }
  auto& gen = *validator.genesis_ptr;
  if (ms.paged && !page_market(slot,cmp::Single{},true)) return;
  invalidate_checked_book();
  auth::init(*ms.committed_state, gen, market_id);
  for (uint32_t i=0;i<runtime::ROOTS;++i) ms.committed_state->market.accounts[i].collateral=economics[3+i];
  ms.committed_state->market.total_collateral=total;
  ms.committed_state->settle.terms = terms;
#if TC_RELIST
  ms.committed_state->market.k = int64_t(terms.k);
#endif
  ms.committed_state->ring = &imports;
  ms.committed_state->ring_mode = settle::RING_CHECK;
  ms.market_id = market_id;
  ms.active = 1;
  ms.rows = 0;
  ms.lazy_promoted_through = 0;
  ms.stream_root_known = 0;
  ms.executed_position = 0;
  ms.queued_position = 0;
  ms.term=ms.position=0;
  copy32(ms.genesis_id, expected);
  copy32(ms.applied_id, expected);
  for (auto& byte : ms.chain_id) byte = 0;
  if(ms.paged) { activate_market(slot); reset_market_scratch(); }
  out[0] = 0;
#endif
}

// Export is a snapshot. A null destination queries its exact size. A cold
// export copies its existing image without changing the active market.
extern "C" __global__ void tc_live_sink_dehydrate_market(uint32_t slot,void* dst,uint64_t cap,uint64_t* out) {
  parallel::GridGroup g{nullptr};
  if(!g.rank()) out[0]=out[1]=0;
#if TC_UNIFIED
  (void)slot; (void)dst; (void)cap;   // no image of the unified engine (protocol/market_compress.cuh): refused, out[0] 0
#else
  if(slot>=MAX_MARKETS || !market_slots[slot].active) return;
  auto& m=market_slots[slot];
  if(dst && (!cmp::aligned_ptr(dst) || (!(m.paged && dst==m.compressed_buf && cap<=m.compressed_cap) &&
                                        storage_used(dst,cap)))) return;
  if(!m.committed_state) {
    if(!g.rank()) {
      page_work.ok=cmp::validate<runtime::ROOTS,runtime::SESSIONS,TC_HISTORY>(m.compressed_buf,m.compressed_len,page_work);
      out[1]=m.compressed_len;
    }
    g.sync();
    if(!page_work.ok || !dst || cap<m.compressed_len) return;
    auto* from=static_cast<const uint8_t*>(m.compressed_buf);
    for(uint64_t i=g.rank();i<m.compressed_len;i+=g.size()) static_cast<uint8_t*>(dst)[i]=from[i];
    g.sync();
    if(!g.rank()) out[0]=1;
    return;
  }
  if(!switch_market_slot(slot,g)) return;
  if(!g.rank()) capture_market(m);
  g.sync();
  bool ok=cmp::dehydrate(live_committed(validator),market_keys(),m,dst,cap,out+1,page_work,g);
  if(!g.rank()) out[0]=ok;
#endif
}
extern "C" __global__ void tc_live_sink_hydrate_market(uint32_t slot,uint32_t hot_idx,const void* src,uint64_t len,uint64_t* out) {
  parallel::GridGroup g{nullptr};
  bool ok=false;
  if(slot<MAX_MARKETS && hot_idx<HOT_MARKET_SLOTS && src && market_slots[slot].paged &&
      ((src==market_slots[slot].compressed_buf && len<=market_slots[slot].compressed_cap) || !storage_used(src,len)))
    ok=page_market(slot,g,false,hot_idx,src,len);
  if(!g.rank()) out[0]=ok;
}
extern "C" __global__ void tc_live_sink_market_vram_stats(uint64_t* out) {
  if(blockIdx.x || threadIdx.x) return;
  for(unsigned i=0;i<4;++i) out[i]=0;
  for(auto& m:market_slots) if(m.active) {
    ++out[0];
    if(m.committed_state) ++out[1]; else { ++out[2]; out[3]+=m.compressed_len; }
  }
  out[4]=page_evictions; out[5]=page_hydrations;
}

extern "C" __global__ void tc_live_sink_select_market(uint32_t slot, uint64_t* out) {
  parallel::GridGroup g{nullptr};
  const bool ok = switch_market_slot(slot, g);
  if (!g.rank() && out) out[0] = ok ? 1 : 0;
}
#endif
