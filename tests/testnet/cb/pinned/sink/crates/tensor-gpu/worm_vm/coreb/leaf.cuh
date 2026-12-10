#pragma once
// The format B leaves of a tick's placements (coreb/leaf.rs, pinned there byte for byte; WVMCB001's tick records carry
// them). A WORM_TICK applied at position P whose tick placed n orders takes positions P .. P + n: P's leaf is the v2
// row leaf binding the manifest head after the whole tick (the sink's worm_vm_leaf, code n); placement j's (1 <= j <=
// n), at P + j, binds only the tick id and j:
//   placement_request(P, j) = sha256(pad32("amoeba/tensor/worm-vm-place/v2") || u64 P || u32 j)
//   placement_leaf(P, j)    = sha256(pad32("amoeba/tensor/event-leaf/b1") || placement_request(P, j)
//                                    || head(P + j, status 2, filled 22, rested j))
// head = u64 position || u8 status || u8 0 || u16 0 || u32 0 (fills) || u32 filled || u32 rested || u64 0, the
// sink's commitment/format_b.cuh outcome_head of a row without fills (its event_leaf with no fill records).
#include "common.cuh"

namespace tc_worm::coreb {

constexpr uint32_t LEAF_KIND_TICK = 22;  // WORM_TICK: the kind every position of a tick event names
constexpr uint8_t LEAF_CONTROL_STATUS = 2;

WORM_FN void placement_request(uint64_t tick_id, uint32_t j, uint8_t out[32]) {
    HashSink s;
    sha_begin(s.sha);
    s.len = 0;
    put_pad32(s, "amoeba/tensor/worm-vm-place/v2");
    put64(s, tick_id);
    put32(s, j);
    hash_end(s, out);
}
// The 32-byte head of a row without fills (position, status, reason 0, fills 0, filled, rested, notional 0).
WORM_FN void leaf_head(uint64_t position, uint8_t status, uint32_t filled, uint32_t rested, uint8_t out[32]) {
    for (unsigned i = 0; i < 32; ++i)
        out[i] = 0;
    wr64(out, position);
    out[8] = status;
    wr32(out + 16, filled);
    wr32(out + 20, rested);
}
// The leaf at position tick_id + j: the tick's j-th placed order.
WORM_FN void placement_leaf(uint64_t tick_id, uint32_t j, uint8_t out[32]) {
    uint8_t request[32], head[32];
    placement_request(tick_id, j, request);
    leaf_head(tick_id + j, LEAF_CONTROL_STATUS, LEAF_KIND_TICK, j, head);
    HashSink s;
    sha_begin(s.sha);
    s.len = 0;
    put_pad32(s, "amoeba/tensor/event-leaf/b1");
    s.add(request, 32);
    s.add(head, 32);
    hash_end(s, out);
}

} // namespace tc_worm::coreb
