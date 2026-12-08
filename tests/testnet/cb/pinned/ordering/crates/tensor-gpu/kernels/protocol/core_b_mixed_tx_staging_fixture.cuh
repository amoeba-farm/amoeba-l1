// Dedicated input stream builds immutable original-order pair facts. The bulk and repair ring
// owners keep their existing cursor, credit, publication and rewind rules.
constexpr uint32_t INTERIOR_SLOT_BYTES=(body_pack::INTERIOR_PAYLOAD+15u)&~15u;
__device__ uint32_t stage_mode, stage_next, stage_range=MAX_RANGES, stage_offsets[MAX_RANGES];
__device__ uint64_t staged_pair_capacity;
__device__ uint32_t* stage_codes;
__device__ uint8_t* stage_payload;
__device__ uint64_t stage_ranges,stage_hits,stage_misses,stage_payload_reads;
constexpr uint32_t STAGE_SPLIT_NATIVE_STRIPE = 4;
__device__ bool split_native_stripe;
__device__ uint64_t native_stripe_splits;
__device__ unsigned long long stage_valid;

TC_FN uint32_t exact_interior_phase(const uint8_t* body,uint32_t k,uint32_t begin,uint32_t lane) {
  uint32_t phase=0;
  if (!lane) phase=body_pack::interior_phase(body,state.counts[k],begin);
  phase=__shfl_sync(0xffffffffu,phase,0);
  return body_pack::interior_fits(body+begin,phase,lane) ? phase : body_pack::STRIDE;
}

extern "C" __global__ void tc_term_interior_stage_size(uint32_t mode,uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  out[0]=out[1]=0;
  if (live.who || !state.source || !api_source::grid_rx_enabled || !body_pack::mixed_interior ||
      !native_tx_waves || stage_codes || live.published || mode<1 || mode>2) return;
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) return;
#endif
  uint64_t n=0;
  for (uint32_t k=1;k<range_ring::configured(state.count);++k) {
    stage_offsets[k]=uint32_t(n);
    if (!body_pack::fixed(k)) n+=state.sizes[k]/body_pack::PAIR;
  }
  if (n>UINT32_MAX) return;
  staged_pair_capacity=n;
  out[0]=n*sizeof(uint32_t);
  out[1]=mode==2 ? n*INTERIOR_SLOT_BYTES : 0;
}

// Codes start at zero. Each built entry is written and release-published once, never recycled.
extern "C" __global__ void tc_term_interior_stage_attach(uint32_t options,uint32_t* codes,uint8_t* payload,uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  const uint32_t mode=options & ~STAGE_SPLIT_NATIVE_STRIPE;
  if (!live.who && !live.published && !stage_codes && codes && staged_pair_capacity &&
      ((mode==1 && !payload) || (mode==2 && payload))) {
    stage_codes=codes; stage_payload=payload; stage_mode=mode; stage_next=1;
    split_native_stripe=(options & STAGE_SPLIT_NATIVE_STRIPE)!=0;
  }
  out[0]=stage_mode | (split_native_stripe ? STAGE_SPLIT_NATIVE_STRIPE : 0u);
}

extern "C" __global__ void tc_term_interior_stage_plan() {
  if (blockIdx.x || threadIdx.x || !stage_mode) return;
  stage_range=MAX_RANGES;
  while (stage_next<state.count && (body_pack::fixed(stage_next) || state.sizes[stage_next]<body_pack::PAIR)) ++stage_next;
  if (stage_next<state.count && api_source::ready(stage_next)) {
    stage_range=stage_next++;
    ++stage_ranges;
  }
}

extern "C" __global__ void tc_term_interior_stage_build() {
  const uint32_t k=stage_range;
  if (k>=state.count || !stage_mode) return;
  const uint32_t lane=threadIdx.x%32, warps=blockDim.x*gridDim.x/32;
  const uint32_t first=(blockIdx.x*blockDim.x+threadIdx.x)/32, n=state.sizes[k]/body_pack::PAIR;
  const auto* body=state.source+state.offsets[k];
  uint32_t good=0;
  for (uint32_t pair=first;pair<n;pair+=warps) {
    const uint32_t begin=pair*body_pack::PAIR, slot=stage_offsets[k]+pair;
    const uint32_t phase=exact_interior_phase(body,k,begin,lane);
    if (phase<body_pack::STRIDE) {
      ++good;
      if (stage_payload) {
        body_pack::interior_pack(body+begin,phase,stage_payload+uint64_t(slot)*INTERIOR_SLOT_BYTES,lane);
        __threadfence();
        __syncwarp();
      }
    }
    if (!lane) CheckedPairs(stage_codes[slot]).store(phase+1,cuda::memory_order_release);
  }
  if (!lane && good) atomicAdd(&stage_valid,static_cast<unsigned long long>(good));
}

extern "C" __global__ void tc_term_interior_stage_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=stage_mode;out[1]=staged_pair_capacity;out[2]=stage_ranges;out[3]=stage_valid;
  out[4]=stage_hits;out[5]=stage_misses;out[6]=stage_payload_reads;out[7]=native_stripe_splits;
}
