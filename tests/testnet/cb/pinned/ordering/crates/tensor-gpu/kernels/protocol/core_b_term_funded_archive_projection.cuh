// Reversible storage for bodies whose omitted fields match the fixed layout.
constexpr uint32_t PROJECTION_HEADER=8, PROJECTION_VERSION=0x31504154; // "TAP1"

extern "C" __global__ void tc_term_funded_archive_project(uint32_t k, uint32_t raw_size,
    const uint8_t* raw, uint32_t archive_size, uint8_t* compact, uint32_t* bad) {
  const uint32_t rank=blockIdx.x*blockDim.x+threadIdx.x, width=blockDim.x*gridDim.x;
  if (!k || !body_pack::fixed(k) || !raw || !compact || raw_size!=state.sizes[k] ||
      archive_size!=PROJECTION_HEADER+body_pack::RETAINED*state.counts[k]) {
    if (!rank) atomicOr(bad,1u);
    return;
  }
  const body_pack::Layout layout{state.counts[k],raw_size};
  if (!rank) {
    auth::write32(compact,PROJECTION_VERSION);
    auth::write32(compact+4,layout.count);
  }
  uint32_t changed=0;
  for (uint32_t i=rank;i<raw_size;i+=width) {
    const int32_t at=layout.retained(i);
    if (at<0) changed|=raw[i]^layout.expected(i);
    else compact[PROJECTION_HEADER+at]=raw[i];
  }
  if (changed) atomicOr(bad,1u);
}

extern "C" __global__ void tc_term_funded_archive_restore(uint32_t k, uint32_t archive_size,
    const uint8_t* compact, uint32_t raw_size, uint8_t* raw, uint32_t* bad) {
  const uint32_t rank=blockIdx.x*blockDim.x+threadIdx.x, width=blockDim.x*gridDim.x;
  if (!k || !body_pack::fixed(k) || !raw || !compact || raw_size!=state.sizes[k] ||
      archive_size!=PROJECTION_HEADER+body_pack::RETAINED*state.counts[k] ||
      auth::read32(compact)!=PROJECTION_VERSION || auth::read32(compact+4)!=state.counts[k]) {
    if (!rank) atomicOr(bad,1u);
    return;
  }
  const body_pack::Layout layout{state.counts[k],raw_size};
  for (uint32_t i=rank;i<raw_size;i+=width) {
    const int32_t at=layout.retained(i);
    raw[i]=at<0?layout.expected(i):compact[PROJECTION_HEADER+at];
  }
}
