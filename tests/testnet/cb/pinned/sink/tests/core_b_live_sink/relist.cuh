// Included only by weekly futures builds. Wire words are little-endian uint64.
namespace relist {
constexpr uint64_t MARK = 0x315453494c455257ull;  // "WRELIST1"
struct Record { uint64_t week_number, expiry_ts, lo_value, value_per_tick, k; };
static_assert(sizeof(Record) == 40);

template<class St> TC_FN Record current(const St& s) {
  const auto& t = s.settle.terms;
  return {s.settle.relist_week, s.settle.relist_expiry, t.lo_value, t.value_per_tick, t.k};
}

template<class St> TC_FN bool may_open(const St& s, const Record& next) {
  if (s.settle.record.phase != settle::PHASE_FINAL || s.market.live ||
      !next.week_number || next.week_number != s.settle.relist_week + 1 ||
      next.expiry_ts <= s.settle.relist_expiry ||
      !settle::terms_valid({next.lo_value, next.value_per_tick, next.k})) return false;
#if TC_CREDIT
  // Open has no shortfall redemption state. Outstanding claims must stay redeemable in Final.
  if (s.market.credit_limit || s.market.short_d || s.market.short_r) return false;
#endif
#if TC_RANGES
  if (s.market.pool_pay_at_0 || s.market.pool_e_bound) return false;
  for (uint32_t p = 0; p < TICKS; ++p) if (s.market.pool_slope[p]) return false;
  for (uint32_t a = 0; a < ACCOUNTS; ++a) {
    if (s.market.prem[a]) return false;
    for (uint32_t j = 0; j < RG_MAX_CLAIMS; ++j)
      if (s.market.claims[a][j].range || s.market.claims[a][j].lots) return false;
  }
#endif
  for (uint32_t a = 0; a < runtime::ROOTS; ++a)
    if (s.market.accounts[a].net_lots) return false;
  return true;
}

template<class St> TC_FN bool install(St& s, const uint64_t* tail) {
  const auto& t = s.settle.terms;
  if (!tail[1] || !tail[2] || tail[3] != t.lo_value || tail[4] != t.value_per_tick || tail[5] != t.k)
    return false;
  s.settle.relist_week = tail[1];
  s.settle.relist_expiry = tail[2];
  return true;
}
} // namespace relist
