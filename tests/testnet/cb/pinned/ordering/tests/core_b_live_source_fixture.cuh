// Included inside stream_fixture, after the funded receiver. A separate
// module may keep working while the producer handles further socket traffic.
namespace live_source {
namespace mb=tc::consensus::coreb::live_mailbox;
struct Pin { uint32_t slot; uint64_t generation; };
__device__ mb::Queue* queue;
__device__ uint64_t produced, retired;
__device__ Pin pins[mb::SLOTS][mb::RANGES];
__device__ uint32_t attached_role;

__device__ uint64_t input_notice;
namespace notice = tc::consensus::coreb::execution_notice;

extern "C" __global__ void tc_term_live_execution_notice(uint64_t* address) {
  if (!blockIdx.x && !threadIdx.x && !queue && !produced) notice::words = address;
}

TC_FN void announce_input() {
  if (notice::words) notice::signal(notice::INPUT, ++input_notice);
}

#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_DURABLE_EXEC_SPILL && TC_CB_TERM_MAILBOX_BODY_GROUPS
TC_FN bool frozen_ingress(uint32_t k, uint32_t slot, mb::Body& body) {
  const auto& state = funded::state;
  const auto& e = batch::tc_wire[live.who][slot];
  // The verified groups describe exactly the immutable leader ingress extent.
  if (!state.execution_groups || !state.execution_group_generation[k] ||
      state.execution_group_generation[k] != state.generation[k] ||
      state.generation[k] != e.generation || state.slot[k] != slot ||
      !state.local_delivery || funded::api_source::ingress != state.source ||
      !funded::api_source::ready(k)) return false;
  body = {reinterpret_cast<uint64_t>(state.source + state.offsets[k]),
          state.sizes[k], state.counts[k],
          reinterpret_cast<uint64_t>(state.execution_groups + uint64_t(k)*mb::REPLY_GROUP_BYTES)};
  return true;
}
#endif

#if TC_CB_TERM_EAGER_EXEC
__device__ Pin preview_pin;
__device__ uint32_t preview_offered;

TC_FN void preview_work() {
  if (!queue) return;
  auto& p = queue->preview;
  const auto phase = atomicAdd(&p.phase, 0u);
  if (phase == mb::PREVIEW_COPIED) {
    auto& entry = batch::tc_wire[attached_role][preview_pin.slot];
    if (entry.generation != preview_pin.generation || !entry.pins) { live.error=62; return; }
    --entry.pins;
    atomicExch(&p.phase, mb::PREVIEW_FREE);
  } else if (phase != mb::PREVIEW_FREE) return;

  const auto want = atomicAdd(&p.requested, 0u);
  if (!want || want <= preview_offered || want > open_count()) return;  // ring: only a range whose slot is its own
  const uint32_t k = want - 1;
  if (k < live.verified_commit || !live.got[k] || !funded::state.verified_at[k]) return;
  const auto& held = live.held[k];
  const auto& range = live.ranges[k];
  TermOrderSeal seal{};
  if (held.parts != 1 || !term_body::seal(held, range, seal)) return;
  const auto& part = held.held[0];
  auto& entry = batch::tc_wire[live.who][part.slot];
  if (part.part.from || part.part.count != entry.count || part.part.admitted != entry.count ||
      entry.kind != batch::BODY_KEPT || entry.pins == UINT32_MAX || entry.count > mb::RECORDS) return;
  ++entry.pins;
  preview_pin = {part.slot, entry.generation};
  p.ordinal = want;
  p.prior = live.anchors[k]; p.target = live.anchors[k+1]; p.range = range;
  p.body = {reinterpret_cast<uint64_t>(entry.data()), entry.total, entry.count};
#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_DURABLE_EXEC_SPILL && TC_CB_TERM_MAILBOX_BODY_GROUPS
  frozen_ingress(k, part.slot, p.body);
#endif
  preview_offered = want;
  __threadfence(); atomicExch(&p.phase, mb::PREVIEW_READY);
  announce_input();
}
#endif

#if TC_CB_TERM_DURABLE_EXEC_SPILL
extern "C" __global__ void tc_term_live_source_layout(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    out[0]=sizeof(mb::Queue);
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
    out[1]=mb::REPLY_GROUP_BYTES;
#endif
  }
}
#endif
extern "C" __global__ void tc_term_live_source_attach(mb::Queue* target,uint32_t role) {
  if (!blockIdx.x && !threadIdx.x && !queue && role<N && live.who==role) {
    attached_role=role; queue=target;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    funded::state.spill_queue = target;
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
    if (queue->ack_lookahead_enabled) funded::lookahead_bodies = queue->ack_bodies;
#endif
  }
}
TC_FN void release_copied() {
#if TC_CB_TERM_EAGER_EXEC
  preview_work();
#endif
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  funded::refresh_spill_retired();
#endif
  while (queue && retired<produced) {
    const uint32_t index=retired%mb::SLOTS;
    auto& item=queue->items[index];
    if (!atomicAdd(&item.copied,0u)) return;
    __threadfence();
    if (item.sequence!=retired+1) { live.error=40; return; }
    for (uint32_t j=0;j<item.range_count;++j) {
      const auto& pin=pins[index][j];
#if TC_CB_TERM_DURABLE_EXEC_SPILL
      if (!pin.generation) continue; // the exact archive owns these bytes for this run
#endif
      auto& e=batch::tc_wire[attached_role][pin.slot];
      if (e.generation!=pin.generation || !e.pins) { live.error=41; return; }
      --e.pins;
    }
    ++retired;
  }
}
TC_FN bool publish(uint32_t prior,uint32_t end,const term_wire::ProofFrame<N>& proof, bool tentative=false) {
  if (!queue) return true;
  release_copied();
  const uint32_t index=produced%mb::SLOTS, width=end-prior;
  auto& item=queue->items[index];
  const uint32_t phase=atomicAdd(&item.phase,0u);
  if (phase==mb::FAILED) { live.error=42; return false; }
  if (phase!=mb::FREE && (phase!=mb::APPLIED || produced-retired>=mb::SLOTS)) return false;
  __threadfence();
  if (!width || width>mb::RANGES || proof.header.phase!=TERM_COMMIT ||
      !term_same_anchor(proof.header.target,live.anchors[end])) { live.error=43; return false; }
  // Verify all source ownership before taking any extra pin. This fixture's
  // input is one whole kept body per range. A sliced/multipart body fails closed.
  for (uint32_t j=0;j<width;++j) {
    const auto& h=live.held[prior+j]; const auto& r=live.ranges[prior+j]; TermOrderSeal seal{};
    if (h.parts!=1 || !term_body::seal(h,r,seal)) { live.error=44; return false; }
    const auto& part=h.held[0]; const auto& e=batch::tc_wire[live.who][part.slot];
    if (part.part.from || part.part.count!=e.count || part.part.admitted!=e.count ||
        e.kind!=batch::BODY_KEPT || e.pins==UINT32_MAX || e.count>mb::RECORDS) { live.error=45; return false; }
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    if (!tentative && funded::state.execution_archive && (!funded::state.durable_at[prior+j] ||
        e.total!=funded::state.sizes[prior+j] || e.count!=funded::state.counts[prior+j])) { live.error=56; return false; }
#endif
  }
  wire::Writer writer{item.proof,sizeof(item.proof),0,true};
  if (!term_wire::put_proof(writer,members.genesis,MARKET,proof)) { live.error=46; return false; }
  item.wire_size=writer.used; item.prior=live.anchors[prior]; item.target=live.anchors[end];
  item.range_count=width; item.sequence=produced+1; item.copied=0; item.copied_ns=item.applied_ns=0;
  item.market_slot=0; item.market_id=MARKET;
  for (uint32_t j=0;j<width;++j) {
    const uint32_t k=prior+j;
    const auto& part=live.held[k].held[0];
    item.ranges[j]=live.ranges[k];
#if TC_CB_TERM_EXTERNAL_API && TC_CB_TERM_DURABLE_EXEC_SPILL && TC_CB_TERM_MAILBOX_BODY_GROUPS
    // The same durable readback remains required before a committed handoff.
    if (!tentative && funded::state.durable_at[k] && frozen_ingress(k, part.slot, item.body[j])) {
      pins[index][j]={};
      continue;
    }
#endif
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    if (!tentative && funded::state.execution_archive) {
      const auto& state=funded::state;
      pins[index][j]={};
      item.body[j]={reinterpret_cast<uint64_t>(state.execution_slot(k)),state.sizes[k],state.counts[k]};
      continue;
    }
#endif
    auto& e=batch::tc_wire[live.who][part.slot]; ++e.pins;
    pins[index][j]={part.slot,e.generation};
    item.body[j]={reinterpret_cast<uint64_t>(e.data()),e.total,e.count};
  }
  item.accepted_ns=now_ns(); ++produced;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
  funded::state.spill_produced=produced;
#endif
  __threadfence(); atomicExch(&item.phase,mb::READY);
  announce_input();
  return true;
}
extern "C" __global__ void tc_term_live_source_retire(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  release_copied(); out[0]=produced; out[1]=retired; out[2]=live.error;
}
} // namespace live_source
