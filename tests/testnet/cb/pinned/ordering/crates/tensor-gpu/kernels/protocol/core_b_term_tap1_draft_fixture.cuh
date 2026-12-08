// This entry runs exclusively after selection and before any draft pointer,
// tiled root, or archive-copy launch can observe the canonical byte array.
extern "C" __global__ void tc_term_tap1_rx_restore() {
  constexpr uint32_t groups=32;
  const uint32_t j=blockIdx.x/groups;
  if (!archive_draft_open || j>=body_job_count || !tap1_rx::pool) return;
  const auto& job=body_jobs[j];auto& entry=batch::tc_wire[live.who][job.slot];
  auto* owner=tap1_rx::matching(job.slot,job.range,entry);
  if (!owner || owner->raw_ready || entry.state!=batch::W_JOB) return;
  const body_pack::Layout layout{entry.count,entry.total};
  uint8_t* raw=entry.data();uint8_t* compact=tap1_rx::tape(job.slot);
  const uint32_t lane=threadIdx.x%32,warp=(blockIdx.x%groups*blockDim.x+threadIdx.x)/32;
  for (uint32_t pair=warp;pair<(entry.total+body_pack::PAIR-1)/body_pack::PAIR;pair+=groups*blockDim.x/32) {
    const uint32_t h=2*pair;
    const auto p=body_pack::part(layout,h);
    const uint32_t halves=(p.size+body_pack::FRAME-1)/body_pack::FRAME;
    const uint32_t mask=(1u<<halves)-1;
    const uint32_t deferred=(owner->deferred[h/32]>>(h%32))&mask;
    uint32_t bad=0;
    if (deferred==mask) {
      body_pack::unpack_vector(layout,p,compact+PROJECTION_HEADER+p.projected-1,raw+p.start,lane);
    } else {
      // The scalar path preserves actual first-observed raw halves. Certify and
      // capture only their bytes before offering the compact archive directly.
      for (uint32_t part=0;part<halves;++part) {
        const uint32_t start=p.start+part*body_pack::FRAME;
        for (uint32_t b=start+lane;b<min(start+body_pack::FRAME,entry.total);b+=32) {
          const int32_t at=layout.retained(b);
          if (deferred&(1u<<part)) raw[b]=at<0?layout.expected(b):compact[PROJECTION_HEADER+at];
          else if (at<0) bad|=raw[b]^layout.expected(b);
          else compact[PROJECTION_HEADER+at]=raw[b];
        }
      }
    }
    const uint32_t invalid=__ballot_sync(0xffffffffu,bad!=0);
    __syncwarp();
    if (!lane) {
      if (invalid) atomicOr(&owner->eager_bad,1u);
      if (deferred) atomicOr(&owner->expanded[h/32],deferred<<(h%32));
    }
  }
}

// Output starts with the original four-word descriptors followed by compact
// alternatives. Each block publishes one job, after all restore CTAs retire.
extern "C" __global__ void tc_term_tap1_rx_loans(uint64_t* out,uint32_t capacity) {
  const uint32_t j=blockIdx.x;
  if (j>=capacity || j>=body_job_count || !archive_draft_open || !tap1_rx::pool) return;
  const auto& job=body_jobs[j];auto& entry=batch::tc_wire[live.who][job.slot];
  uint64_t* row=out+4*j;
  auto* owner=tap1_rx::matching(job.slot,job.range,entry);
  if (!owner) { if (!threadIdx.x) out[4*capacity+j]=0; return; }
  bool missing=false;
  for (uint32_t w=threadIdx.x;w<tap1_rx::WORDS;w+=blockDim.x)
    missing|=(owner->deferred[w]&~owner->expanded[w])!=0;
  const bool incomplete=__syncthreads_or(missing);
  if (threadIdx.x) return;
  out[4*capacity+j]=0;
  if (incomplete || entry.state!=batch::W_JOB || row[0]!=job.range+1 ||
      row[1]!=entry.generation || row[2]!=entry.total || row[3] || owner->raw_ready ||
      !equal(entry.id,body_id(job.range),32)) {
    row[3]=0;
    live.error=117;
    return;
  }
  owner->raw_ready=1;
  uint8_t* compact=tap1_rx::tape(job.slot);
  if (!owner->eager_bad) {
    auth::write32(compact,PROJECTION_VERSION);auth::write32(compact+4,entry.count);
    out[4*capacity+j]=reinterpret_cast<uint64_t>(compact);atomicAdd(&tap1_rx::compact_loans,1ull);
  } else atomicAdd(&tap1_rx::mixed_fallbacks,1ull);
  // The wait lane always compares against this restored native generation.
  // TAP1's compact pointer is only the provisional file payload.
  tap1_bind_wait_echo(job.range,job.slot,entry.generation,entry.total,entry.data());
  row[3]=reinterpret_cast<uint64_t>(entry.data());atomicAdd(&tap1_rx::restored_jobs,1ull);
}
