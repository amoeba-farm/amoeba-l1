// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: tc_live_sink_init and the private state banks (TC_CB_TERM_EAGER_EXEC: marks, discarding a
// private prefix, the market scratch reset).

extern "C" __global__ void tc_live_sink_init(mb::Queue* queue,uint32_t role,const uint8_t* authority,uint32_t length,
                                            const uint8_t* expected,const uint64_t* economics,uint64_t* out
#if TC_MARKET_TRANSFER
                                            ,uint64_t econ_bytes,const uint8_t* group,uint64_t group_bytes
#elif TC_RELIST
                                            ,uint64_t econ_bytes
#endif
                                            ) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=1;
#if TC_CB_100K_SCALE
  if (!validator.genesis_ptr || !validator.stream_candidate_ptr) return;
  auto& gen = *validator.genesis_ptr;
  auto& cand = *validator.stream_candidate_ptr;
#else
  auto& gen = validator.genesis;
  auto& cand = validator.stream_candidate;
#endif
  if (!queue || role>=N || local.queue ||
      !tc::runtime::genesis(authority,length,MARKET,gen,committee,crypto_work,hot,grant) ||
      !equal(committee.genesis,expected,32) || !term_fixed_authority(committee)) return;
  // A bridge deposit (kind 12, bridge_chain.cuh) is checked against the genesis hot keys.
  tc::bridge_chain::load_hot(committee,N);
#if TC_MARKET_TRANSFER
  constexpr uint64_t prefix=4+4ull*runtime::ROOTS+4*TC_CREDIT+2*TC_ORACLE_CASH;
  if (!economics || econ_bytes%8 || econ_bytes<8*prefix+80 || economics[3+4*runtime::ROOTS]) return;
#endif
#if TC_RELIST && !TC_MARKET_TRANSFER
  constexpr uint64_t prefix=4+4ull*runtime::ROOTS+4*TC_CREDIT+2*TC_ORACLE_CASH;
  if (!economics || econ_bytes%8 || econ_bytes/8 <= prefix ||
      economics[prefix] != econ_bytes/8-prefix-1) return;
#endif
#if TC_UNIFIED
  // The unified engine's economics (the unified contract 14.2): UNIFECO1, R, the faucet
  // flag, D, S, the rows, the directory and the sections (written into the engine after auth::init below), then the
  // carried part. Here only the flag (the genesis's), as a futures opening's last economics word is.
  if (economics[0] != uni_term::ECON_MARK || economics[2] > 1) return;
  gen.test_faucet = economics[2] != 0;
#if !TC_TEST_FAUCET
  if (gen.test_faucet) return;   // a build without the test faucet refuses an opening that asks for it
#endif
#elif TC_SPOT
  // The spot market's economics (cb_live_term_openings.py opening_economics, its spot form; spot_state.py): the grid
  // [lo, step, LOT], each root's quote (USDC), then in service mode each root's base (AMBA), quote received, quote
  // sent, the faucet flag, base received, base sent. A grid no market can hold, or either asset's total past 2^62,
  // refuses the opening. A spot market never settles: its terms stay zero.
  settle::Terms terms{};
  { if (!spot_grid_valid(economics[0], economics[1], economics[2])) return;
    uint64_t quote=0, base=0;
    for (uint32_t i=0;i<runtime::ROOTS;++i) {
      if (economics[3+i]>CO_TOTAL_MAX-quote) return;
      quote+=economics[3+i];
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
      if (economics[3+runtime::ROOTS+i]>CO_TOTAL_MAX-base) return;
      base+=economics[3+runtime::ROOTS+i];
      auth::write64(gen.base[i],economics[3+runtime::ROOTS+i]);
#else
      auth::write64(gen.base[i],0);
#endif
      auth::write64(gen.quote[i],economics[3+i]);
    }
    auth::write64(gen.grid_lo,economics[0]); auth::write64(gen.grid_step,economics[1]);
    auth::write64(gen.grid_lot,economics[2]); }
#else
  settle::Terms terms{}; terms.lo_value=economics[0]; terms.value_per_tick=economics[1]; terms.k=economics[2];
#endif
#if TC_SPOT || TC_UNIFIED
#elif defined(TC_TRAFFIC_ROOTS)
  // Traffic harness switch: economics carries one genesis collateral a root (3 + ROOTS words).
#if TC_RANGES
  // A long range can hold a negative cash balance. Check solvency after opening its range and book.
  { __int128 total = 0;
    if (!settle::terms_valid(terms)) return;
    for (uint32_t i = 0; i < runtime::ROOTS; ++i) {
      total += int64_t(economics[3 + i]);
      auth::write64(gen.collateral[i], economics[3 + i]);
    }
    if (total < 0 || total > CO_TOTAL_MAX) return;
  }
#else
  { uint64_t total=0; if (!settle::terms_valid(terms)) return;
    for (uint32_t i=0;i<runtime::ROOTS;++i) { if (economics[3+i]>CO_TOTAL_MAX-total) return; total+=economics[3+i]; }
    for (uint32_t i=0;i<runtime::ROOTS;++i) auth::write64(gen.collateral[i],economics[3+i]); }
#endif
#else
  if (!settle::terms_valid(terms) || economics[3]>CO_TOTAL_MAX || economics[4]>CO_TOTAL_MAX-economics[3]) return;
  for (uint32_t i=0;i<2;++i) auth::write64(gen.collateral[i],economics[3+i]);
#endif
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING && !TC_UNIFIED
  // Service mode: the dev chain's deposits (docs/bridge.md) come through the
  // test faucet (collateral spec C6: test networks only); its flag is the last economics word (3 + 4 * ROOTS).
  gen.test_faucet=economics[3+4*runtime::ROOTS]!=0;
#if !TC_TEST_FAUCET
  // A build without the test faucet (production, tc.cuh TC_TEST_FAUCET=0) refuses an opening that asks for it.
  if (gen.test_faucet) return;
#endif
#endif
  // The same genesis state and test settlement terms as runtime_actor. This
  // public listener owns no signing key and never enters Basic dispatch.
  invalidate_checked_book();
  auth::init(cand,gen,MARKET);
  for (uint32_t i=0;i<runtime::ROOTS;++i)
    for (uint32_t b=0;b<32;++b) carried_bridge_recipients[i][b]=0;
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  // Service mode (docs/runtime.md): a term opens with the previous term's state. The
  // economics then carry, after the collateral, one opening net position a root, then each root's received
  // and sent totals (3 + 4 * ROOTS words), then the faucet flag. The positions of a market sum to zero, and
  // each account's collateral already holds its cash. The counters carry so that a deposit's total, sent
  // again after a rollover, credits nothing twice.
#if TC_UNIFIED
  // The unified engine (14.2): its rows, directory and sections, checked (uni_term::open_engine); out[1] the reason.
  uint32_t engine_why = 0;
  const uint64_t engine_words = uni_term::open_engine(cand.market, economics, UINT64_MAX, runtime::ROOTS, &engine_why);
  if (!engine_words) { out[1] = engine_why; return; }
  uni::kept_reset(cand.kept);   // written whole above: the kept trees are rebuilt at the first root
#elif TC_SPOT
  // The spot market: no position; each root's base came in through the genesis (above), its counters here.
  for (uint32_t i=0;i<runtime::ROOTS;++i) {
    auto& r=cand.market.accounts[i];
    r.quote_received=economics[3+2*runtime::ROOTS+i]; r.quote_sent=economics[3+3*runtime::ROOTS+i];
    r.base_received=economics[4+4*runtime::ROOTS+i]; r.base_sent=economics[4+5*runtime::ROOTS+i];
  }
#else
  { __int128 sum=0;
    for (uint32_t i=0;i<runtime::ROOTS;++i) {
      const int64_t n=int64_t(economics[3+runtime::ROOTS+i]);
      sum+=n; cand.market.accounts[i].net_lots=n;
      cand.market.accounts[i].received=economics[3+2*runtime::ROOTS+i];
      cand.market.accounts[i].sent=economics[3+3*runtime::ROOTS+i];
    }
#if TC_RANGES
  }
#else
    if (sum) return; }
#endif
#endif
#endif
  validator.exec_authority_prefix.valid=0;
#if !TC_UNIFIED
  cand.settle.terms=terms;
#if TC_RELIST
  cand.market.k=int64_t(terms.k);
  cand.settle.relist_week=cand.settle.relist_expiry=0;
#endif
#endif
  cand.ring=&imports; cand.ring_mode=settle::RING_CHECK;
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  // The rest of the chain's committed state (docs/runtime.md,
  // "Terms and rollover"): the chain id, the position the term continues from, the resting book in its priority and
  // every account's root cursor, session table and nonce windows (open_carried above). out[1]: why refused.
#if TC_CREDIT
  // The credit line (docs/markets.md), right after the faucet flag: credit_owner (u64:
  // an account, or CREDIT_NONE 0xFFFFFFFF), credit_limit, short_d, short_r (CREDIT_WORDS); the carried part after
  // them. The owner's row already holds its cash plus the line. open_carried checks them against the phase.
  { const uint64_t* c=economics+4+4*runtime::ROOTS;
    if (c[0]!=CREDIT_NONE && c[0]>=runtime::ROOTS) { out[1]=12; return; }
    cand.market.credit_owner=uint32_t(c[0]); cand.market.credit_limit=c[1];
    cand.market.short_d=c[2]; cand.market.short_r=c[3]; }
#if TC_ORACLE_CASH
  // The oracle's two totals (docs/oracle.md), right after the credit words; open_carried checks them.
  { const uint64_t* o=economics+4+4*runtime::ROOTS+CREDIT_WORDS;
    cand.market.oracle_in=o[0]; cand.market.oracle_out=o[1]; }
#endif
#endif
#if TC_UNIFIED
  const uint64_t* carried=economics+engine_words;          // after the engine part (14.2)
#elif TC_SPOT
  const uint64_t* carried=economics+4+6*runtime::ROOTS;   // after the faucet flag, base received and base sent
#else
  const uint64_t* carried=economics+4+4*runtime::ROOTS+4*TC_CREDIT+2*TC_ORACLE_CASH;
#endif
#if TC_MARKET_TRANSFER
  const uint64_t n=carried[2], k=carried[3];
  if (n>xfer::CAP || k>runtime::ROOTS) return;
  const uint64_t words=10+15*n+2*k;
  if (econ_bytes/8<prefix+words+8) return;
  const uint64_t* next=carried+words;
  if (next[0]!=econ_bytes/8-prefix-words-1 ||
      !open_transfer(cand.market,group,group_bytes,reinterpret_cast<const uint8_t*>(carried),8*words,
                     reinterpret_cast<const uint8_t*>(next+1))) return;
  transfer_journal::init(cand.market);
  carried=next;
#endif
  out[1]=open_carried(cand,gen,carried);
  if (out[1]) return;
#if TC_CB_CHAIN_RECEIPT_ROOTS
  // The rolling frontier counts the market's positions (core_b_rolling.cuh): from the opening's on.
  merkle::transcript_init(tc_rolling_frontier[role].tree);
  tc_rolling_frontier[role].applied=cand.market.executed;
#endif
#endif
  validator.link.identity=role; tc_cb[role].seeded=1; exec_attach(&workload,&scratch);
#if TC_CB_TEST_STATE_BANK
  for (uint32_t b=2;b<LIVE_STATE_BANKS;++b) live_state_extra[b-2]=&extra_banks[b-2];
#endif
#if TC_MARKET_TRANSFER
  static_assert(XT::H==TC_HISTORY && xfer::BANKS==LIVE_STATE_BANKS);
  for (unsigned i=0;i<LIVE_STATE_BANKS;++i) {
    auto& bank=live_bank(validator,i);
    xfer::banks[i]=&bank.market; auth::receipt_banks[i]=bank.receipts;
  }
#endif
  local.queue=queue; local.role=role; copy32(local.applied.id,expected);
#if TC_CB_100K_SCALE
  auto& ms = market_slots[0];
  ms.active = 1;
  ms.market_id = MARKET;
  ms.rows = 0;
  ms.lazy_promoted_through = 0;
  ms.stream_root_known = 0;
  ms.executed_position = 0;
  ms.queued_position = 0;
  capture_market(ms);
  ms.last_used_seq=++page_sequence;
  copy32(ms.genesis_id, expected);
  for (uint32_t i = 0; i < 32; ++i) ms.chain_id[i] = auth::chain_named ? auth::chain_named_id[i] : 0;
  active_market_slot = 0;
#endif
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  // Nothing executes until tc_live_sink_check_opening has verified this opening on the card.
  for (uint32_t i = 0; i < 32; ++i) config_network[i] = authority[40 + i];
  opening_checked = 0; local.error = OPENING_UNCHECKED;
#endif
  out[0]=0;
}

#if TC_CB_TERM_EAGER_EXEC
TC_FN bool private_anchor_matches(const Row& cached, const TermAnchor& certified, uint32_t count) {
  return cached.ordered == certified.position && equal(cached.node, certified.id, 32) &&
      cached.applied + cached.refused == count;
}

// ---- Discard and continue ----
// Private executions run on the canonical engine, so each one moves the state ring
// to its next bank and changes a few words outside it. A Mark keeps those words as
// they were after the execution of row tag-1 (tag 0: before any row), next to the
// bank holding that state. While at most LIVE_STATE_BANKS-1 rows run ahead of the
// public cursor, the marks and banks of every row from the public one on are
// intact, so returning to row t is: take bank and words of mark t, forget rows >= t.
struct Mark {
  uint64_t tag, executed_position, queued_position, spec_revision, publications;
  uint32_t bank, results_next, stream_root_known, pad;
  uint8_t stream_root[32];
  TermAnchor anchor;
#if TC_CB_CHAIN_RECEIPT_ROOTS
  RollingFrontier frontier;
  uint64_t ready_next, rolling_produced, rolling_unavailable;
#endif
};
__device__ Mark marks[LIVE_STATE_BANKS];

// Rank zero, after exec_finish of the row that ends at `anchor` (tag = its index + 1).
TC_FN void mark_save(uint64_t tag, const TermAnchor& anchor) {
  if (!local.discard_ready) return;
  auto& m = marks[tag % LIVE_STATE_BANKS];
  const auto& lane = tc_cb[local.role];
  m.tag = tag; m.bank = live_state_bank; m.publications = live_state_bank_publications;
  m.executed_position = lane.executed_position; m.queued_position = lane.queued_position;
  m.spec_revision = lane.spec_revision; m.results_next = lane.results_next;
  m.stream_root_known = validator.stream_root_known; copy32(m.stream_root, validator.stream_root);
  m.anchor = anchor;
#if TC_CB_CHAIN_RECEIPT_ROOTS
  m.frontier = tc_rolling_frontier[local.role];
  m.ready_next = tc_rolling_ready[local.role].next;
  m.rolling_produced = tc_rolling_produced[local.role];
  m.rolling_unavailable = tc_rolling_unavailable[local.role];
#endif
}

#if TC_CB_CUT_BANK_AHEAD
// This listener owns its committed execution grid and bank ring. A future
// bank may not be any public/private rollback target, even at maximum lead.
TC_FN void offer_future_bank() {
  auto& lease = copy_ahead;
  lease.allowed = 0;
  lease.permission_owner = &validator;
  lease.permission_generation = tc_cb_exec.generation;
  if (!local.queue || local.error || live_state_bank_mode != 1 || LIVE_STATE_BANKS < 3 ||
      tc_cb_speculative.owner != nullptr || exec_speculative(tc_cb_exec) || exec_promoted(tc_cb_exec)) return;
  const uint32_t dest = live_bank_next(live_bank_next(live_state_bank));
  if (local.private_mode) {
    if (!local.discard_ready || local.private_rows < local.rows ||
        local.private_rows - local.rows >= LIVE_STATE_BANKS) return;
    for (uint32_t i = local.rows; i <= local.private_rows; ++i) {
      const auto& mark = marks[i % LIVE_STATE_BANKS];
      if (mark.tag != i || mark.bank == dest) { ++copy_ahead_stats[2]; return; }
    }
  } else if (!local.role) return;
  lease.allowed = 1;
}
extern "C" __global__ void tc_live_copy_ahead_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (unsigned i = 0; i < 4; ++i) out[i] = copy_ahead_stats[i];
}
#endif
// The bank holding the public state (after row rows-1), or null.
TC_FN const Mark* public_mark() {
  const auto& m = marks[local.rows % LIVE_STATE_BANKS];
  return local.discard_ready && m.tag == local.rows ? &m : nullptr;
}

// Rank zero, only after a COMMIT checked as valid ordered row t differently from the
// private row t: forget private rows t.. and return the engine to its state after
// row t-1, exactly as if they had never run. No job may be in flight.
TC_FN bool discard_private(uint32_t t) {
  const auto& m = marks[t % LIVE_STATE_BANKS];
  auto& lane = tc_cb[local.role];
  if (!local.discard_ready || t < local.rows || t >= local.private_rows || m.tag != t ||
      lane.q_live || lane.exec_busy || batch::tc_batch.phase != batch::EMPTY) return false;
#if TC_LIVE_SINK_MUTANT
  // Variant 5: a silent bleed. The discarded row's accounts (collateral, net lots)
  // stay in the restored bank; every count and cursor is right.
  if (mutated(5)) {
    const auto& from = live_bank(validator, live_state_bank).market.accounts;
    auto& to = live_bank(validator, m.bank).market.accounts;
    for (uint32_t a = 0; a < ACCOUNTS; ++a) to[a] = from[a];
  }
#endif
#if TC_CB_CUT_BANK_AHEAD
  copy_ahead.ready = 0;
  copy_ahead.allowed = 0;
#endif
#if TC_WORM_VIEW
  worm_seq_bump();  // odd: the committed bank goes back
#endif
  invalidate_checked_book();
  if (!mutated(1)) { live_state_bank = m.bank; live_state_bank_publications = m.publications; }
#if TC_WORM_VIEW
  worm_seq_bump();  // even
#endif
  if (!mutated(3)) {
    lane.executed_position = m.executed_position; lane.queued_position = m.queued_position;
    lane.results_next = m.results_next;
  }
  lane.spec_revision = m.spec_revision;
  tc_cb_speculative.owner = nullptr;
  validator.stream_root_known = m.stream_root_known; copy32(validator.stream_root, m.stream_root);
#if TC_CB_CHAIN_RECEIPT_ROOTS
  if (!mutated(2)) {
    tc_rolling_frontier[local.role] = m.frontier;
    tc_rolling_ready[local.role].next = m.ready_next;
    tc_rolling_produced[local.role] = m.rolling_produced;
    tc_rolling_unavailable[local.role] = m.rolling_unavailable;
  }
#endif
  // Their trace stamps go too: a stamped row is a promoted row (the driver checks it).
  for (uint32_t i = t; i < local.private_rows; ++i) local.private_started[i] = local.private_finished[i] = 0;
  ++local.private_discards;
  local.private_discarded_rows += local.private_rows - t;
  local.private_rows = t;
  local.private_anchor = m.anchor;
  __threadfence();
  return true;
}

TC_FN bool same_range(const TermRange& a, const TermRange& b) {
  return a.term == b.term && a.begin == b.begin && a.end == b.end &&
      equal(a.parent, b.parent, 32) && equal(a.orders, b.orders, 32);
}
#endif

#if TC_CB_100K_SCALE
TC_FN void reset_market_scratch() {
  frames_loaded_seq=UINT64_MAX;
#if TC_CB_TEST_STATE_BANK && TC_CB_CUT_BANK_AHEAD
  copy_ahead.ready=copy_ahead.allowed=0;
#endif
#if TC_CB_TERM_EAGER_EXEC
  local.preview_seal.orders=0;
  local.private_rows=local.rows;
  local.private_anchor=local.applied;
  tc_cb_speculative.owner=nullptr;
#if TC_CB_TEST_STATE_BANK
  if(local.private_mode) mark_save(local.rows,local.applied);
#endif
#endif
}
#endif
