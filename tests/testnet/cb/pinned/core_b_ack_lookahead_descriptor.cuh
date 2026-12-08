#pragma once

// Shared by ordering and execution modules in one CUDA context. The ordering
// GPU publishes an immutable source for signature arithmetic. The default
// publication happens after checked durable readback.
namespace tc::consensus::coreb::ack_lookahead {
constexpr uint32_t DESCRIPTORS = 2049;
struct Descriptor {
  uint64_t address, begin;
  uint32_t size, count, ready;
};
} // namespace tc::consensus::coreb::ack_lookahead
