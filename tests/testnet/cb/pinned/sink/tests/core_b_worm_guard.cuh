// The worm guard's set-up in the live sink (TC_WORM_GUARD; crates/tensor-gpu/worm). Included at the end of
// core_b_live_sink.cu. Slot assignment stands in for the stake rules, which are a policy decision (for
// testing, slots are assigned directly): every validator calls tc_live_sink_worm_assign with the same list, in the same
// order, after tc_live_sink_init and before its first range, so every committed state holds the same table.
#pragma once

// args: slot, owner account, home validator, the model id (8 bytes), guard {levels_max, band, max_size,
// position_limit, max_age}. out[0] = 0 when taken, else a reason; out[1..4] = the table digest's first 32 bytes.
extern "C" __global__ void tc_live_sink_worm_assign(uint32_t slot, uint32_t owner, uint32_t home, const uint8_t* model,
                                                    const uint32_t* guard, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  if (!local.queue) return;                          // after tc_live_sink_init
  out[0] = 2;
  if (local.rows || local.consumed) return;          // before the first range
  out[0] = 3;
  if (slot >= worm::SLOTS || owner >= ACCOUNTS || home >= N || home == 0 || !model) return;  // home: a follower
  auto& state = live_committed(validator);
  auto& t = state.worm;
  for (uint32_t v = 0; v < N && v < worm::SENDERS; ++v) for (uint32_t i = 0; i < 32; ++i) t.senders[v][i] = committee.hot[v][i];
  auto& rec = t.slots[slot];
  rec = {};
  rec.owner = owner; rec.home = home;
  for (uint32_t i = 0; i < 8; ++i) rec.model[i] = model[i];
  rec.levels_max = guard[0]; rec.band = guard[1]; rec.max_size = guard[2]; rec.position_limit = guard[3];
  rec.max_age = guard[4];
  // A term that opens on a carried book (open_carried; docs/runtime.md) holds the owner's
  // quotes of the term before as ordinary resting orders, and the table starts empty each term. They become the
  // slot's resting quotes, so the slot's first WORM replaces them as it replaces its own: the owner's orders in book
  // order (bids then asks, price ascending, oldest first), at most QUOTES (traffic/worm_events.py Table.assign).
  const auto& m = state.market;
  for (uint32_t side = 0; side < 2; ++side)
    for (uint32_t p = 0; p < TICKS && rec.nresting < worm::QUOTES; ++p)
      for (uint32_t at = m.levels[side][p].head; at != NIL && rec.nresting < worm::QUOTES; at = m.orders[at].next)
        if (m.orders[at].account == owner) {
          rec.resting[rec.nresting] = m.orders[at].position; rec.resting_side[rec.nresting] = uint8_t(side);
          rec.resting_price[rec.nresting] = uint16_t(p); ++rec.nresting;
        }
  worm::slot_changed(t, slot);
  out[0] = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    uint64_t w = 0;
    for (uint32_t k = 0; k < 8; ++k) w |= uint64_t(t.digest[8 * i + k]) << (8 * k);
    out[1 + i] = w;
  }
}

// The table as the committed state holds it now: out = one Slot record (worm.cuh) of `slot`, then the digest.
extern "C" __global__ void tc_live_sink_worm_slot(uint32_t slot, uint8_t* out) {
  if (blockIdx.x || threadIdx.x || slot >= worm::SLOTS) return;
  const auto& t = live_committed(validator).worm;
  const auto* bytes = reinterpret_cast<const uint8_t*>(&t.slots[slot]);
  for (uint32_t i = 0; i < sizeof(worm::Slot); ++i) out[i] = bytes[i];
  for (uint32_t i = 0; i < 32; ++i) out[sizeof(worm::Slot) + i] = t.digest[i];
}
