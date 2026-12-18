TC_FN void post_delta(int64_t& value, int64_t delta) {
  if (delta) atomicAdd(reinterpret_cast<unsigned long long*>(&value), static_cast<unsigned long long>(delta));
}

TC_FN void post_reserve(CoAgg& agg, uint32_t side, int64_t qty, uint32_t price) {
  post_delta(side == BID ? agg.bid_lots : agg.ask_lots, qty);
  post_delta(side == BID ? agg.bid_cost : agg.ask_cost, qty * price);
}

// The ordered walk left each uncertified account current and emitted the
// exact FIFO effects. Certified accounts require no reads during that walk,
// so their additive effects can be applied by independent event workers.
template<class Group>
__device__ __noinline__ void post_certified(MarketState& market, const TxVector* events,
    const Outcome* outcomes, const FillRecord* fills, const uint32_t* fill_start, uint32_t count,
    const uint8_t* certified, Group group) {
  for (uint32_t i = group.rank(); i < count; i += group.size()) {
    const auto& event = events[i];
    const auto& out = outcomes[i];
    if (out.status != STATUS_ACCEPTED || (event.op != OP_LIMIT && event.op != OP_CANCEL)) continue;
    const uint32_t taker = event.account, side = event.side;
    const bool deferred = !certified || certified[taker] == 3;
    if (event.op == OP_CANCEL) {
      if (deferred) post_reserve(market.agg[taker], side, -int64_t(out.rested), event.price);
      continue;
    }

    int64_t net = 0, cash = 0;
    for (uint32_t j = 0; j < out.fills; ++j) {
      const auto& fill = fills[fill_start[i] + j];
      const uint32_t maker = fill.maker_account, price = fill.price, qty = fill.qty;
      const int64_t lots = side == BID ? int64_t(qty) : -int64_t(qty);
      const int64_t cost = lots * price * market_k(market);
      if (!certified || certified[maker] == 3) {
        post_reserve(market.agg[maker], side ^ 1, -int64_t(qty), price);
        if (maker != taker) {
          post_delta(market.accounts[maker].net_lots, -lots);
          post_delta(market.accounts[maker].collateral, cost);
        }
      }
      if (deferred && maker != taker) { net += lots; cash -= cost; }
    }
    if (deferred) {
      post_delta(market.accounts[taker].net_lots, net);
      post_delta(market.accounts[taker].collateral, cash);
      post_reserve(market.agg[taker], side, out.rested, event.price);
    }
  }
}

