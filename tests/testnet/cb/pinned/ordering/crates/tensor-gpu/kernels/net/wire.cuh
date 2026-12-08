#pragma once
// The UDP bridge's device side (-DTC_BRIDGE):
// the rings of wire_abi.h, written and read on the GPU. Only the GPU looks
// inside a frame; the host moves whole records. Ring sizes are allocations.
#include "wire_abi.h"
#include "packet.cuh"

namespace tc::bridge {
static_assert(sizeof(tc_wire_record) == TC_WIRE_RECORD_BYTES && sizeof(tc_wire_record) % 16 == 0, "wire record layout");
static_assert(sizeof(tc_wire_peer) == 16 && sizeof(tc_wire_attach) % 16 == 0, "wire attach layout");
TC_FN bool pow2(uint64_t x) { return x && !(x & (x - 1)); }
TC_FN uint64_t load_volatile(uint64_t address) { return *(volatile const uint64_t*)address; }
TC_FN void store_volatile(uint64_t address, uint64_t value) { *(volatile uint64_t*)address = value; }
// Outbound: the frame's first `length` bytes into the next slot, then the
// slot's header, a system fence, then the producer count (wire_abi.h 2.3).
// False when the ring is full (the host has not sent what is there): the
// caller keeps the frame at its TX head. `tail_seen` caches the host's count.
template<typename Frame>
TC_FN bool put(const tc_wire_attach& a, uint64_t& produced, uint64_t& tail_seen, const Frame& frame, uint32_t length,
               uint32_t lane, uint32_t addr, uint16_t port) {
  if (produced - tail_seen >= a.out_capacity) {
    tail_seen = load_volatile(a.out_tail);
    if (produced - tail_seen >= a.out_capacity) return false;
  }
  auto* slot = (tc_wire_record*)a.out_records + (produced & (a.out_capacity - 1));
  // 16-byte stores (the frame and the slot's bytes are both 16-aligned; the
  // frame buffer is larger than any length copied, so the last word reads
  // inside it).
  const uint4* s = (const uint4*)frame.bytes; uint4* d = (uint4*)slot->bytes;
  for (uint32_t i = 0; i < (length + 15) / 16; ++i) d[i] = s[i];
  slot->length = length; slot->lane = uint16_t(lane); slot->pad0 = 0; slot->addr = addr; slot->port = port; slot->pad1 = 0;
  __threadfence_system();
  store_volatile(a.out_head, ++produced);
  return true;
}
// Inbound: the slot of ring r at count `taken`, or null when the host has
// copied nothing more in. Its bytes are read with L1-bypassing loads (copy).
TC_FN const tc_wire_record* peek(const tc_wire_attach& a, uint32_t r, uint64_t taken) {
  if (load_volatile(a.in_head[r]) == taken) return nullptr;
  __threadfence();
  return (const tc_wire_record*)a.in_records[r] + (taken & (a.in_capacity[r] - 1));
}
template<typename Frame>
TC_FN void copy(Frame& frame, const tc_wire_record* slot, uint32_t length) {
  const uint4* s = (const uint4*)slot->bytes; uint4* d = (uint4*)frame.bytes;
  for (uint32_t i = 0; i < (length + 15) / 16; ++i) d[i] = __ldcg(s + i);
}
// The slot is taken: its bytes were copied out before the count moves.
TC_FN void take(const tc_wire_attach& a, uint32_t r, uint64_t& taken) {
  __threadfence_system();
  store_volatile(a.in_tail[r], ++taken);
}
} // namespace tc::bridge
