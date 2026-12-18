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
#if TC_UNIFIED
  // The unified engine (contract 14.1): `position` is the chain's; a TRADE, CASH or IMPORT row's section position (the
  // outcome's: a resting order's id, what a CANCEL names) is control | pad << 32. So is a deposit's (kinds 12 and 23:
  // BRIDGE_IN on the first live section, whose position its leaf binds; contract 20.5), so its client can prove it.
  if (result.kind==auth::TRADE || result.kind==auth::CASH || result.kind==7u /* settle::IMPORT_KIND */ ||
      result.kind==12u /* bridge_chain::DEPOSIT_KIND */ || result.kind==23u /* bridge_chain::FUND_KIND */) {
    out.control=uint32_t(result.trade.position); out.pad=uint32_t(result.trade.position>>32);
  }
#if TC_UNIFIED_WORM_VM
  // The engine's worm (docs/worm.md 6.8, stage 3): an applied v2 row (kinds 19-22, control 0:
  // not a paired root's AWAITING_BACKUP) is the engine's event too, its leaf over the bank section's position (the
  // outcome's), so its reply carries that position as the rows above do; its head's status is the engine's (0), not
  // a control head's, which tells the two apart (service/row_proofs.py proven_leaf).
  else if (result.kind>=19u && result.kind<=22u && !result.control) {
    out.control=uint32_t(result.trade.position); out.pad=uint32_t(result.trade.position>>32);
  }
#endif
#endif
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
