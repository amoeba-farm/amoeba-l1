#pragma once
// Wire and shared GPU outbox for the funded UDP API benchmark fixture.
#include <stddef.h>
#include "../crates/tensor-gpu/kernels/protocol/fragments.cuh"
#include "../crates/tensor-gpu/kernels/net/wire_abi.h"

namespace tc::consensus::coreb::external_api {
constexpr uint32_t ID=6, HEADER=32, RECORDS=TC_CB_TERM_LIVE_RECORDS, OUTBOX_SLOTS=8;
static_assert(ID<=TC_WIRE_PEERS);

struct Result {
  uint8_t request[32];
  uint64_t position;
  uint32_t admission, kind, control;
  uint8_t status, reason, reserved[2];
  uint32_t fills, filled, rested, pad;
  uint64_t notional;
};
static_assert(sizeof(Result)==80 && offsetof(Result, position)==32 &&
              offsetof(Result, notional)==72);
constexpr uint32_t PER_PACKET=(transport::FRAGMENT_BYTES-HEADER)/sizeof(Result);

constexpr uint32_t BODY_REPLY_ROWS=32, BODY_REPLY_GROUPS=(RECORDS+BODY_REPLY_ROWS-1)/BODY_REPLY_ROWS;
struct Range {
  uint32_t count;
  Result records[RECORDS];
  uint8_t body_groups[BODY_REPLY_GROUPS][32];
};

// The execution sink writes each complete range and releases produced.
// The term source retires it only after it has queued every UDP response.
struct Outbox {
  uint32_t produced, released, compact_body_replies;
  Range ranges[OUTBOX_SLOTS];
};

TC_FN void capture_fields(Result& out, auth::Admission admission, const auth::Result& result) {
  out={};
  out.admission=admission;
#if TC_WORM_VM
  // A v2 refusal names its class and code in result.control (worm_vm_auth.cuh; apply_with zeroes the result first, so
  // any other MALFORMED reads 0): the sender sees why. It takes no position, and no certified root holds it.
  if (admission==auth::WORM_REFUSED || admission==auth::MALFORMED) { out.control=result.control; return; }
#endif
  if (admission!=auth::APPLIED) return;
  out.position=result.position;
  out.kind=result.kind;
  out.control=result.control;
  out.status=result.trade.status;
  out.reason=result.trade.reason;
  out.fills=result.trade.fills;
  out.filled=result.trade.filled;
  out.rested=result.trade.rested;
  out.notional=result.trade.notional;
}
TC_FN void capture(Result& out, const auth::Request& request, auth::Admission admission,
                   const auth::Result& result) {
  capture_fields(out,admission,result);
  Sha256 hash;
  sha_init(&hash);
  sha_update(&hash,request.bytes,request.length);
  sha_final(&hash,out.request);
}
} // namespace tc::consensus::coreb::external_api
