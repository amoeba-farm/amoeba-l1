#pragma once

#if TC_CB_TERM_EXECUTION_NOTICE
namespace tc::consensus::coreb::execution_notice {
// Each GPU producer owns a separate cache line in the mapped host buffer.
// These stamps request resources. The sink checks its actual inputs.
enum Slot : unsigned { COMMIT = 0, PREVIEW = 8, API_ROOM = 16, RECEIPT_ROOM = 24, CONTINUE = 32 };
__device__ uint64_t* words;

TC_FN void signal(Slot slot, uint64_t stamp) {
  if (!words) return;
  auto* target = words + slot;
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(target), "l"(stamp) : "memory");
}
} // namespace tc::consensus::coreb::execution_notice
#endif
