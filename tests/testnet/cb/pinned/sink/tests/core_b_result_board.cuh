#pragma once
// The result board (docs/state-commitments.md): fixed layout shared by
// the execution sink and the ordering module of one validator, in one CUDA context. The sink, which holds
// no keys, writes each executed range's result here; the ordering module, which holds the validator's hot
// key, signs it (core_b_result_certificate.cuh). This header is byte-identical in pinned/sink/tests and
// pinned/ordering/tests.
//
// Slot k describes the k-th executed range of the term (the sink's row k, the ordering module's range k).
// Its index is k % SLOTS, so the board is already a ring for when range slots are reused (decision 9); today
// a term has at most SLOTS ranges and nothing wraps. A slot is valid for range k when `stamp == k + 1`; the
// sink writes the fields, fences, then stores the stamp, then raises `produced`.
#include <stdint.h>
namespace tc::consensus::coreb::result_board {
#if TC_CB_TERM_EXTENDED_CORPUS
constexpr uint32_t SLOTS = 2049;
#elif TC_CB_TERM_LONG_CORPUS
constexpr uint32_t SLOTS = 513;
#else
constexpr uint32_t SLOTS = 129;
#endif
struct Slot {
  uint32_t stamp, pad;
  uint64_t position;                                  // the range's anchor position (the sink row's `ordered`)
  uint8_t node[32], state_root[32], receipt_root[32];
};
struct Board {
  uint32_t produced, pad;
  Slot slots[SLOTS];
};
static_assert(sizeof(Slot) == 112, "result board slot layout");
} // namespace tc::consensus::coreb::result_board
