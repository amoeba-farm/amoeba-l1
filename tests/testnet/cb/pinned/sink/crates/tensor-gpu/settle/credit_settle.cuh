// Settlement with credit (section 2.5), after the payout pass: P the owner's row, real = P - L. real >= 0: the owner
// keeps real, D = 0. real < 0: the owner's row 0, D = -real, R = total - P (everyone else's payouts). The total is the
// rows' sum again (total - P + the owner's new row, by I2), the line 0. Returns D.
TC_FN uint64_t credit_settle(MarketState& m) {
  const uint64_t L = m.credit_limit;
  m.credit_limit = 0; m.short_d = 0; m.short_r = 0;
  if (m.credit_owner == CREDIT_NONE || m.credit_owner >= ACCOUNTS) return 0;
  Balance& o = m.accounts[m.credit_owner];
  const __int128 P = o.collateral, real = P - (__int128)L;
  if (real >= 0) {
    o.collateral = int64_t(real);
    m.total_collateral -= L;
    return 0;
  }
  const uint64_t R = m.total_collateral - uint64_t(P);
  o.collateral = 0;
  m.total_collateral = R;
  m.short_d = uint64_t(-real);
  m.short_r = R;
  return m.short_d;
}
