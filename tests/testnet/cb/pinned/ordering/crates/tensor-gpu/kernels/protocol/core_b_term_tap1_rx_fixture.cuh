// Scratch owned by the single funded receive CTA, then by the frozen archive job.
namespace tap1_rx {
constexpr uint32_t MAX_RAW = batch::BODY_HEAD + (8+body_pack::STRIDE)*batch::MAX;
constexpr uint32_t MAX_HALVES = (MAX_RAW+body_pack::FRAME-1)/body_pack::FRAME;
constexpr uint32_t WORDS = (MAX_HALVES+31)/32;
constexpr uint32_t BYTES = PROJECTION_HEADER + body_pack::RETAINED*batch::MAX;
struct Slot {
  uint64_t generation;
  uint32_t range, raw_ready, eager_bad;
  uint32_t deferred[WORDS], expanded[WORDS];
};
__device__ Slot slots[batch::WIRE_SLOTS_];
__device__ uint8_t* pool;
__device__ unsigned long long restored_jobs, compact_loans, mixed_fallbacks, deferred_halves;

TC_FN uint8_t* tape(uint32_t slot) { return pool + uint64_t(slot)*BYTES; }
TC_FN Slot* matching(uint32_t slot,uint32_t k,const batch::Entry& entry) {
  if (!pool || slot>=batch::WIRE_SLOTS_) return nullptr;
  auto& s=slots[slot];
  return s.generation==entry.generation && s.range==k ? &s : nullptr;
}
TC_FN bool needs_restore(uint32_t slot,uint32_t k,const batch::Entry& entry) {
  const auto* s=matching(slot,k,entry);
  return s && !s->raw_ready;
}
TC_FN Slot* begin_wave(uint32_t slot,uint32_t k,const batch::Entry& entry) {
  if (!pool || slot>=batch::WIRE_SLOTS_ || entry.state!=batch::W_PART || !entry.generation ||
      !body_pack::fixed(k) || !k) return nullptr;
  auto& s=slots[slot];
  if (s.generation!=entry.generation || s.range!=k) {
    for (uint32_t w=0;w<WORDS;++w) s.deferred[w]=s.expanded[w]=0;
    s.range=k; s.raw_ready=s.eager_bad=0; s.generation=entry.generation;
  }
  return &s;
}
// The padded mapped frame was staged in shared memory. Both words of the
// unaligned read fit inside transport::Frame, including its final spare word.
TC_FN void retain(body_pack::Part p,const uint8_t* marker,uint8_t* compact,uint32_t lane) {
  uint8_t* dst=compact+PROJECTION_HEADER+p.projected;
  const uint8_t* src=marker+1;
  static_assert(body_pack::HEADER+body_pack::MAX_PAYLOAD+4<=sizeof(transport::Frame{}.bytes));
  const uint32_t n=p.length-1, head=min((4u-uint32_t(reinterpret_cast<uintptr_t>(dst)&3u))&3u,n);
  if (lane<head) dst[lane]=src[lane];
  const uint32_t whole=(n-head)/4;
  for (uint32_t i=lane;i<whole;i+=32) {
    const uint8_t* at=src+head+4*i;
    const auto* word=reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(at)&~uintptr_t(3));
    const uint32_t shift=8*(reinterpret_cast<uintptr_t>(at)&3u);
    reinterpret_cast<uint32_t*>(dst+head)[i]=shift ? __funnelshift_r(word[0],word[1],shift) : word[0];
  }
  const uint32_t tail=head+4*whole;
  if (tail+lane<n) dst[tail+lane]=src[tail+lane];
}
extern "C" __global__ void tc_term_tap1_rx_attach(uint8_t* memory,uint64_t bytes,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  const uint64_t required=uint64_t(BYTES)*batch::WIRE_SLOTS_;
  out[0]=required;out[1]=0;
  if (!memory) return;
  if (bytes!=required || (reinterpret_cast<uintptr_t>(memory)&15u) || pool ||
      !live.who || live.who>=N || !state.configured || state.taken || state.verified ||
      !state.parallel_archive || !body_pack::vector_receive) return;
  pool=memory;out[1]=1;
}
extern "C" __global__ void tc_term_tap1_rx_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) {
    out[0]=!!pool;out[1]=deferred_halves;out[2]=restored_jobs;
    out[3]=compact_loans;out[4]=mixed_fallbacks;
  }
}
} // namespace tap1_rx
