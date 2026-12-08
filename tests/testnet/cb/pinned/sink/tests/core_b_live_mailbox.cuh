#pragma once
#include "core_b_execution_notice.cuh"
#if TC_CB_TERM_ACK_LOOKAHEAD
#include "../../core_b_ack_lookahead_descriptor.cuh"
#endif
// Fixed layout shared by separate CUDA modules in one context. W_HELD and
// EventRing objects never cross this interface. The source owns immutable
// body bytes until the sink has verified and copied them for this generation.
#include "../crates/tensor-gpu/kernels/protocol/core_b_term_prefix.cuh"
#ifndef TC_CB_TERM_LIVE_RECORDS
#define TC_CB_TERM_LIVE_RECORDS 2048
#endif
namespace tc::consensus::coreb::live_mailbox {
constexpr uint32_t FRAME=1200, RANGES=TERM_PROOF_RANGES, RECORDS=TC_CB_TERM_LIVE_RECORDS;
constexpr uint32_t REPLY_ROWS=32, REPLY_GROUPS=(RECORDS+REPLY_ROWS-1)/REPLY_ROWS;
constexpr uint32_t REPLY_GROUP_BYTES=REPLY_GROUPS*32;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
constexpr uint32_t SLOTS=129;
#else
constexpr uint32_t SLOTS=4;
#endif
enum Phase : uint32_t { FREE, READY, CHECKED, APPLIED, FAILED };
struct Body {
  uint64_t address;
  uint32_t size, count;
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
  uint64_t verified_groups = 0;
#endif
  TC_FN uint64_t group_address() const {
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
    return verified_groups;
#else
    return 0;
#endif
  }
};
struct Item {
  uint64_t sequence, accepted_ns, copied_ns, applied_ns;
  uint32_t phase, copied, range_count, wire_size;
  uint32_t market_slot, market_id;
  TermAnchor prior, target;
  TermRange ranges[RANGES];
  Body body[RANGES];
  uint8_t proof[FRAME];
};
#if TC_CB_TERM_EAGER_EXEC
enum PreviewPhase : uint32_t { PREVIEW_FREE, PREVIEW_READY, PREVIEW_COPIED };
struct Preview {
  uint32_t phase, requested, ordinal;
  TermAnchor prior, target;
  TermRange range;
  Body body;
};
#endif
struct Queue {
  Item items[SLOTS];
#if TC_CB_TERM_ACK_LOOKAHEAD
  ack_lookahead::Descriptor ack_bodies[ack_lookahead::DESCRIPTORS];
  uint32_t ack_lookahead_enabled;
#endif
#if TC_CB_TERM_EAGER_EXEC
  Preview preview;
#endif
};
} // namespace tc::consensus::coreb::live_mailbox
