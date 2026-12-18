#pragma once
#include "tc.cuh"

namespace tc {
// Prototype format v1; see docs/state-commitments.md. This commits executed state,
// not finality. Encode fields explicitly, never C++ padding, addresses, allocator
// slot identities or dead-slot payloads. Read only while this market is quiescent.
TC_FN void hash_u32(Sha256& h, uint32_t value) {
  uint8_t b[4];
  for (int i = 0; i < 4; ++i) b[i] = value >> (8 * i);
  sha_update(&h, b, 4);
}
TC_FN void hash_u64(Sha256& h, uint64_t value) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = value >> (8 * i);
  sha_update(&h, b, 8);
}
TC_FN bool visit_slot(uint32_t* seen, uint32_t slot) {
  if (slot >= ORDERS) return false;
  uint32_t bit = 1u << (slot % 32);
  if (seen[slot / 32] & bit) return false;
  seen[slot / 32] |= bit;
  return true;
}
#if !TC_UNIFIED
// Format 1 and the book check read a MarketState, which the unified engine does not have (its book check is
// tc/unified.cuh book_sound): hash_u32, hash_u64 and visit_slot above are all a TC_UNIFIED build takes from here.
#if TC_WIDE_BOOK
// A wide book's visit bitmap (ORDERS bits: 64 KiB at 524,288 slots) is far past a thread's stack
// (TC_STACK_BYTES): one bitmap in global memory, held by one caller at a time. The check is one thread's and
// its callers are few (an opening, an export, a root not checked by the grid), so they take turns.
__device__ uint32_t tc_book_seen[(ORDERS + 31) / 32];
__device__ uint32_t tc_book_seen_lock;
TC_FN bool valid_book_structure_with(const MarketState& m, uint32_t* seen);
TC_FN bool valid_book_structure(const MarketState& m) {
  while (atomicCAS(&tc_book_seen_lock, 0u, 1u) != 0u) __nanosleep(256);
  __threadfence();
  for (uint32_t i = 0; i < (ORDERS + 31) / 32; ++i) tc_book_seen[i] = 0;
  const bool ok = valid_book_structure_with(m, tc_book_seen);
  __threadfence();
  atomicExch(&tc_book_seen_lock, 0u);
  return ok;
}
TC_FN bool valid_book_structure_with(const MarketState& m, uint32_t* seen) {
#else
TC_FN bool valid_book_structure(const MarketState& m) {
  uint32_t seen[(ORDERS + 31) / 32] = {};
#endif
  uint32_t live = 0, best_bid = NIL, best_ask = NIL;
  if (m.pad != 0) return false;
  for (uint32_t side = 0; side < 2; ++side) {
    for (uint32_t price = 0; price < TICKS; ++price) {
      const auto& level = m.levels[side][price];
      uint32_t previous = NIL;
      uint64_t position = 0;
      for (uint32_t slot = level.head; slot != NIL; slot = m.orders[slot].next) {
        if (!visit_slot(seen, slot)) return false;
        const auto& order = m.orders[slot];
#if TC_MAKER_SLOTS
        // A slot quote (id with bit 63) is outside the FIFO order; the bank checks it
        // (slots::slots_book_valid). Outside orders keep their rule.
        if (order.prev != previous || order.account >= ACCOUNTS || !order.remaining) return false;
        if (!(order.position >> 63)) {
          if (order.position <= position || order.position > m.executed) return false;
          position = order.position;
        }
        previous = slot; ++live;
#else
        if (order.prev != previous || order.account >= ACCOUNTS || !order.remaining ||
            order.position <= position || order.position > m.executed) return false;
        previous = slot; position = order.position; ++live;
#endif
      }
      if (level.tail != previous) return false;
      if (level.head != NIL) {
        if (side == BID) best_bid = price;
        else if (best_ask == NIL) best_ask = price;
      }
    }
  }
  uint32_t free = 0;
  for (uint32_t slot = m.free_head; slot != NIL; slot = m.orders[slot].next) {
    if (!visit_slot(seen, slot)) return false;
    ++free;
  }
  if (live != m.live || live + free != ORDERS || best_bid != m.best_bid || best_ask != m.best_ask)
    return false;
  // A scratch marker left active could affect the next event. Such a state is
  // not safe to summarize by the logical balances/book alone.
#if TC_HAS_BALANCE_PREFLIGHT
  for (uint32_t a = 0; a < ACCOUNTS; ++a) if (m.preflight.marked[a]) return false;
#endif
  return true;
}

__device__ __noinline__ bool state_commitment(const MarketState& m, uint8_t* out) {
  for (int i = 0; i < 32; ++i) out[i] = 0;
  if (!valid_book_structure(m)) return false;
  const char domain[32] = "amoeba/tensor/v1/market-state";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  hash_u32(h, m.market); hash_u64(h, m.executed); sha_update(&h, m.digest, 32);
  hash_u32(h, TICKS); hash_u32(h, ORDERS); hash_u32(h, ACCOUNTS); hash_u32(h, m.live);
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
#if TC_SPOT
    // Format 1 is not a spot format either: kept compiling (the spot rows' first two words), never used as a root
    // with the spot market on.
    hash_u64(h, uint64_t(m.accounts[a].base));
    hash_u64(h, uint64_t(m.accounts[a].quote));
#else
    hash_u64(h, uint64_t(m.accounts[a].net_lots));
#if TC_COLLATERAL
    // Format 1 is not a collateral format: kept compiling (the collateral rows'
    // first two words), never used as a root with collateral on.
    hash_u64(h, uint64_t(m.accounts[a].collateral));
#else
    hash_u64(h, uint64_t(m.accounts[a].cash_ticks));
#endif
#endif
  }
  for (uint32_t side = 0; side < 2; ++side) {
    for (uint32_t price = 0; price < TICKS; ++price) {
      uint32_t count = 0;
      for (auto slot = m.levels[side][price].head; slot != NIL; slot = m.orders[slot].next) ++count;
      hash_u32(h, count);
      for (auto slot = m.levels[side][price].head; slot != NIL; slot = m.orders[slot].next) {
        const auto& order = m.orders[slot];
        hash_u64(h, order.position); hash_u32(h, order.account); hash_u32(h, order.remaining);
      }
    }
  }
  sha_final(&h, out);
  return true;
}

struct StateCommitment {
  uint64_t executed;
  uint32_t market, valid;
  uint8_t history[32], state[32];
};
static_assert(sizeof(StateCommitment) == 80, "scalar diagnostic layout");
TC_FN void summarize_state(const MarketState& m, StateCommitment& out) {
  out = {};
  out.executed = m.executed; out.market = m.market;
  for (int i = 0; i < 32; ++i) out.history[i] = m.digest[i];
  out.valid = state_commitment(m, out.state);
}
#endif  // !TC_UNIFIED
} // namespace tc
