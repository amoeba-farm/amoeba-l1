#pragma once
#include "core_b_live_mailbox.cuh"
#include "../crates/tensor-gpu/kernels/protocol/core_b_rolling_tree.cuh"

namespace tc::consensus::coreb::term_receipt_wire {
constexpr uint32_t SIGNERS = 4, RECORDS = live_mailbox::RECORDS, RANGES = 129;
constexpr uint32_t PREFIX_BYTES = 88, SHARE_BYTES = PREFIX_BYTES + 64;
constexpr uint32_t PER_FRAME = 31, FRAMES = (RECORDS + PER_FRAME - 1) / PER_FRAME;
constexpr uint32_t SEND_SLOTS = 8, WITNESS_ROLE = 1;
constexpr uint32_t SHARE_KIND = 0x52534301, WITNESS_KIND = 0x52534302;
constexpr uint32_t HEADER_BYTES = 72;

TC_FN uint32_t witness_owner(uint32_t frame, bool sharded) {
  return sharded ? WITNESS_ROLE + frame % (SIGNERS - WITNESS_ROLE) : WITNESS_ROLE;
}

struct Witness {
  uint32_t admission;
  uint8_t receipt[32];
};
static_assert(sizeof(Witness) == 36);

struct ClientRange {
  TermAnchor anchor;
  uint64_t commit_ns;
  uint32_t signers, frames_ready;
  uint32_t seen[(FRAMES + 31) / 32];
  uint8_t shares[SIGNERS][SHARE_BYTES];
};
struct ClientInbox {
  Witness* witnesses;  // One entry per original order in range order.
  uint64_t count;
  uint32_t ranges, record_capacity;
  ClientRange range[RANGES];
};

// Single writer per cursor. The worker publishes a complete exact prefix
// with a release fence, and the term owner releases it after transmission.
struct OutboundRange {
  uint64_t begin;
  RollingPrefix prefix;
  Witness witness[RECORDS];
};
struct Outbox {
  uint32_t produced, released;
  OutboundRange range[SEND_SLOTS];
};
}  // namespace tc::consensus::coreb::term_receipt_wire
