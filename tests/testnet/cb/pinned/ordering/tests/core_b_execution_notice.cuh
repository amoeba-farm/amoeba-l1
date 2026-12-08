#pragma once
namespace tc::consensus::coreb::execution_notice {
constexpr unsigned INPUT = 0, BODY_READY = 1, API_ROOM = 8, RECEIPT_ROOM = 16, CONTINUE = 24;
__device__ uint64_t* words;
TC_FN void signal(unsigned slot, uint64_t stamp) {
  if (words) {
    auto* to = words + slot;
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(to), "l"(stamp) : "memory");
  }
}
}
