// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: readback and test kernels: the rolling-fusion switch, status, rows, the mailbox trace, the
// execution diagnostics, the book, the opened-root check, discard statistics and the TEST ONLY mutant switch.

#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION
extern "C" __global__ void tc_live_receipt_rolling_fusion(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.rows && mode <= 2) tc_receipt_rolling_fusion = mode;
  out[0] = tc_receipt_rolling_fusion;
  out[1] = tc_receipt_rolling_joined;
  out[2] = tc_receipt_rolling_measured;
  out[3] = tc_receipt_rolling_ns;
  out[4] = tc_receipt_rolling_prefilled;
}
#endif

extern "C" __global__ void tc_live_sink_status(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=local.error; out[1]=local.consumed; out[2]=local.rows; out[3]=local.applied.position;
  out[4]=rows_held_from();
}
extern "C" __global__ void tc_live_sink_row(uint32_t index,uint8_t* out) {
  if (blockIdx.x || threadIdx.x || index>=local.rows || index<rows_held_from()) return;
  const auto* bytes=reinterpret_cast<const uint8_t*>(&local.results[index]);
  for (uint32_t i=0;i<sizeof(Row);++i) out[i]=bytes[i];
}

// Ring builds: out[i] is row rows_held_from() + i.
extern "C" __global__ void tc_live_sink_mailbox_trace(uint64_t* out) {
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x, index=rows_held_from()+i;
  if (index<local.rows) out[i]=local.mailbox_observed[index];
}

#if defined(TC_CB_EXEC_DIAG) && TC_CB_EXEC_DIAG
extern "C" __global__ void tc_live_sink_exec_diag(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  static_assert(coreb::STAGES == 16);
  for (uint32_t i=0; i<coreb::STAGES; ++i) out[i]=coreb::tc_cbx_ns[i];
  for (uint32_t i=0; i<7; ++i) out[coreb::STAGES+i]=coreb::tc_cbx_counts[i];
}
#endif

// Independent final readback of the whole funded book and uncached state root.
template<typename S> TC_FN void book_readback(const S& state,uint64_t* out,uint8_t* root) {
  const auto& m=state.market;
#if TC_SPOT
  // The spot market's export words (spot_state.py words; core_b_spot.cuh export_market): live at [2] and ok at [3]
  // as the futures', 13 + 6 x ACCOUNTS + 4 x live words.
  const uint64_t n=spot_term::export_market(m,out);
  out[3]=n && out[3] && auth::commitment(state,actor_genesis(validator),root);
#else
  out[0]=m.executed; out[1]=m.total_collateral; out[2]=m.live; out[3]=0;
  for (uint32_t a=0;a<ACCOUNTS;++a) {
    auto* row=out+4+4*a; const auto& account=m.accounts[a];
    row[0]=uint64_t(account.net_lots); row[1]=account.collateral; row[2]=account.sent; row[3]=account.received;
  }
  uint32_t count=0;
  for (uint32_t side=0;side<2;++side) for (uint32_t tick=0;tick<TICKS;++tick)
    for (uint32_t at=m.levels[side][tick].head;at!=NIL;at=m.orders[at].next) {
      if (at>=ORDERS || count>=ORDERS) return;
      const auto& order=m.orders[at]; auto* row=out+4*(1+ACCOUNTS+count++);
      row[0]=side*1024+tick; row[1]=order.position; row[2]=order.account; row[3]=order.remaining;
    }
  out[3]=count==m.live && auth::commitment(state,actor_genesis(validator),root);
#endif
}
extern "C" __global__ void tc_live_sink_book(uint64_t* out,uint8_t* root) {
  if (blockIdx.x || threadIdx.x) return;
  book_readback(live_committed(validator),out,root);
}

// Check (service mode, at a term's end after the export, the sink idle): what the committed state root binds of
// the term's OPENs. roots = [the state root, the same state's root with its opened root zero (as if no OPEN had
// applied; put back at once), the opened root]; out[0] = both roots computed. The two roots are equal exactly when
// no OPEN applied this term (auth.cuh seal).
extern "C" __global__ void tc_live_sink_opened_check(uint64_t* out,uint8_t* roots) {
  if (blockIdx.x || threadIdx.x) return;
  auto& s=live_committed(validator);
  const auto& g=actor_genesis(validator);
  uint8_t kept[32];
  for (uint32_t i=0;i<32;++i) { kept[i]=s.opened_root[i]; roots[64+i]=kept[i]; }
  bool ok=auth::commitment(s,g,roots);
  for (uint32_t i=0;i<32;++i) s.opened_root[i]=0;
  ok=auth::commitment(s,g,roots+32) && ok;
  for (uint32_t i=0;i<32;++i) s.opened_root[i]=kept[i];
  out[0]=ok;
}

#if TC_CB_TERM_EAGER_EXEC
// The public state (after the last published row) while private rows may run
// ahead, for the abort probe. out[3] = 0 and nothing read when unavailable.
extern "C" __global__ void tc_live_sink_public_book(uint64_t* out,uint8_t* root) {
  if (blockIdx.x || threadIdx.x) return;
  out[3]=0;
  if (const auto* m=public_mark()) book_readback(live_bank(validator,m->bank),out,root);
}

extern "C" __global__ void tc_live_sink_discard_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=local.discard_ready; out[1]=local.private_discards; out[2]=local.private_discarded_rows;
  out[3]=local.private_stale; out[4]=local.private_depth_max; out[5]=LIVE_STATE_BANKS;
  out[6]=live_state_bank; out[7]=live_state_bank_publications;
}
#endif
#if TC_LIVE_SINK_MUTANT
extern "C" __global__ void tc_live_sink_mutant(uint32_t which,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.rows) mutant=which;
  out[0]=mutant;
}
#endif
