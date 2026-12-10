#pragma once
#include "../commitment/tree.cuh"

// Only a bank publication can certify the shared root-check workspace for reuse.
#if TC_BOOK_ROOT_GRID && TC_CB_EXEC_OPENING_MAP && TC_CB_PARALLEL_KEPT_SLOTS && TC_CB_TEST_STATE_BANK && \
    !TC_MAKER_SLOTS && !defined(TC_BOOK_PAR_BREAK_PREV) && !defined(TC_BOOK_PAR_BREAK_CYCLE) && !defined(TC_BOOK_PAR_BREAK_ROUNDS)
#define TC_CB_CHECKED_BOOK_CACHE 1
#else
#define TC_CB_CHECKED_BOOK_CACHE 0
#endif

namespace tc::consensus::coreb {
#if TC_CB_CHECKED_BOOK_CACHE
struct CheckedBookCache {
  const void* owner;
  const MarketState* market_ptr;
  uint64_t publication, executed;
  uint32_t bank, valid;
  uint8_t digest[32];

  TC_FN bool matches(const void* actor, const MarketState& market, uint32_t active_bank, uint64_t published) const {
    return valid && owner == actor && market_ptr == &market && bank == active_bank &&
           publication == published && executed == market.executed && merkle::equal32(digest, market.digest);
  }

  TC_FN bool opening(uint32_t from, uint64_t candidate_executed, uint32_t mode, bool speculative,
                     const void* actor, const MarketState& market, uint32_t active_bank, uint64_t published) const {
    return !from && candidate_executed >= market.executed && mode == 1 && !speculative &&
           matches(actor, market, active_bank, published);
  }

  TC_FN void publish(const void* actor, const MarketState& market, uint32_t active_bank, uint64_t published) {
    owner = actor;
    market_ptr = &market;
    bank = active_bank;
    publication = published;
    executed = market.executed;
    merkle::copy32(digest, market.digest);
    valid = 1;
  }
};
__device__ CheckedBookCache checked_book_cache;
#endif

TC_FN void invalidate_checked_book() {
#if TC_CB_CHECKED_BOOK_CACHE
  checked_book_cache.valid = 0;
#endif
}
}  // namespace tc::consensus::coreb
