// Rank-local control for one exclusive exec_walk attempt. Parent and candidate
// occupy distinct frozen/writable banks of the ordered GPU owner. A retry
// gets a new epoch and zero owned slots even when it reuses the same address.
struct ReceiptLease {
  const auth::Receipt* parent;
  uint64_t opening, epoch;
  uint32_t covered;
  bool failed;
};
struct ReceiptStats {
  uint64_t epoch, closed, inherited_slots, full, partial, warm_fallbacks;
};
__device__ ReceiptStats receipt_stats;

template<typename State>
TC_FN void copy_without_receipts(const State& source, State& target, GridGroup g) {
  static_assert(sizeof(State)%8==0 && alignof(State)>=8);
  static_assert(offsetof(State,receipts)%8==0 && sizeof(source.receipts)%8==0);
  constexpr uint64_t first=offsetof(State,receipts)/8, skip=sizeof(source.receipts)/8;
  const auto* from=reinterpret_cast<const uint64_t*>(&source);
  auto* to=reinterpret_cast<uint64_t*>(&target);
  for (uint32_t i=g.rank(); i<sizeof(State)/8-skip; i+=g.size()) {
    const uint32_t at=i<first ? i : i+skip;
    to[at]=from[at];
  }
}

template<uint32_t H>
TC_FN bool can_cover(ReceiptLease& lease, uint64_t base, uint32_t count) {
  if (!lease.parent) return true;
  const bool valid=lease.epoch==receipt_stats.epoch && base>=lease.opening &&
      base-lease.opening==lease.covered && lease.covered<=H && count<=H-lease.covered;
  lease.failed=!valid;
  return valid;
}

// Each omitted parent slot is copied byte-for-byte exactly once. Successful
// C2 writes have consecutive ranks, so the complement is one circular span.
template<uint32_t H>
TC_FN bool materialize(ReceiptLease* lease, auth::Receipt* dest, GridGroup grid, bool warm) {
  if (!lease || !lease->parent) return true;
  if (lease->epoch!=receipt_stats.epoch || lease->covered>H) {
    lease->failed=true;
    return false;
  }
  static_assert(sizeof(auth::Receipt)%8==0 && alignof(auth::Receipt)>=8);
  constexpr uint32_t words=sizeof(auth::Receipt)/8;
  const uint32_t count=H-lease->covered;
  const uint32_t first=(uint32_t(lease->opening%H)+lease->covered)%H;
  auto* target=reinterpret_cast<uint64_t*>(dest);
  const auto* source=reinterpret_cast<const uint64_t*>(lease->parent);
  // The C2 grid barrier already completed writes in the current interval.
  // A full interval has no inherited data and needs no extra grid barrier.
  if (count) {
    for (uint32_t i=grid.rank(); i<count*words; i+=grid.size()) {
      uint32_t at=first*words+i;
      if (at>=H*words) at-=H*words;
      target[at]=source[at];
    }
    grid.sync();
  }
  if (!grid.rank()) {
    ++receipt_stats.closed; receipt_stats.inherited_slots+=count;
    receipt_stats.full+=!count; receipt_stats.partial+=count && count<H;
    receipt_stats.warm_fallbacks+=warm;
  }
  lease->parent=nullptr;
  return true;
}
