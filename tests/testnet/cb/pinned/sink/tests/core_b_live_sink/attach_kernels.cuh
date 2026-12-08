// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: small setup, switch and statistics kernels: materialize mode, sizes, the Ed25519 table switches, the
// API outbox, result board, row proof and receipt attachments, the row proof pass kernel, the state bank switch
// and receipt visibility stats.

extern "C" __global__ void tc_live_sink_materialize_mode(unsigned mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.rows && mode <= 3) materialize_mode = mode;
  out[0] = materialize_mode;
}
extern "C" __global__ void tc_live_sink_size(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0]=sizeof(mb::Queue);
}
#if TC_ED25519_WIDE_BASE
extern "C" __global__ void tc_live_sink_ed25519_wide_base(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.queue) tc_exec_wide_base = true;
  out[0] = tc_exec_wide_base;
}
#endif
#if TC_ED25519_WIDE_BASE && TC_ED25519_RADIX_SEARCH
extern "C" __global__ void tc_live_sink_fixed_radix(uint32_t bits, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.queue && (bits==6 || bits==8 || bits==10)) {
    tc_exec_wide_base = true;
    tc_exec_fixed_radix = bits;
  }
  out[0]=tc_exec_fixed_radix;
}
#endif
#if TC_CB_TERM_EXTERNAL_API
extern "C" __global__ void tc_term_live_api_outbox_size(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0]=sizeof(api::Outbox);
}
extern "C" __global__ void tc_term_live_api_outbox_attach(api::Outbox* target) {
  if (!blockIdx.x && !threadIdx.x && local.queue && !local.role && !local.rows && !api_results)
    api_results=target;
}
#endif
// The result board (core_b_result_board.cuh), before the first executed range; out: [size, bound].
extern "C" __global__ void tc_live_sink_result_board(rb::Board* target, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (target && local.queue && !local.rows && !results_board) results_board=target;
  out[0]=sizeof(rb::Board); out[1]=results_board!=nullptr;
}
// TEST ONLY: sign a wrong state root from row `from` on (see result_fault_from). out: [from, faulted rows].
extern "C" __global__ void tc_live_sink_result_fault(uint32_t from, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (from!=UINT32_MAX && !local.rows) result_fault_from=from;
  out[0]=result_fault_from; out[1]=result_faulted;
}
#if TC_CB_ROW_PROOFS
// Row proofs (core_b_row_proofs.cuh): the board and its arena (`bytes` in all, the arena after the board), on the
// leader's sink before its first executed range. out: [sizeof(Board), bound]. A null board only reports the size.
extern "C" __global__ void tc_live_sink_row_proofs(rp::Board* target, uint64_t bytes, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (target && bytes>sizeof(rp::Board) && local.queue && !local.role && !local.rows && !proof_board && api_results) {
    target->capacity=bytes-sizeof(rp::Board);
    proof_board=target;
  }
  out[0]=sizeof(rp::Board); out[1]=proof_board!=nullptr;
}
// The board's counts (rp::Count order), then the fill pool's overflows, then the pass's ring: depth, taken, done.
extern "C" __global__ void tc_live_sink_row_proof_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0; i<rp::COUNTS; ++i) out[i]=proof_board ? proof_board->counts[i] : 0;
  out[rp::COUNTS]=rf::overflow;
  out[rp::COUNTS+1]=proof_ring ? proof_ring->depth : 0;
  out[rp::COUNTS+2]=proof_ring ? proof_pass::load(proof_ring->taken) : 0;
  out[rp::COUNTS+3]=proof_ring ? proof_pass::load(proof_ring->done) : 0;
}
// The proof pass's ring (proof_pass above; TC_TERM_ROW_PROOF_PASS=1, the default), after the board and before the
// first executed range: `depth` slots after its head in one allocation. A null target only reports the sizes.
// out: [sizeof(Ring), sizeof(Slot), bound].
extern "C" __global__ void tc_live_sink_row_proof_ring(proof_pass::Ring* target, uint32_t depth, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (target && depth>=2 && depth<=64 && proof_board && !proof_ring && !local.rows) {
    target->gate=target->taken=target->done=0; target->depth=depth;
    __threadfence();
    proof_ring=target;
  }
  out[0]=sizeof(proof_pass::Ring); out[1]=sizeof(proof_pass::Slot); out[2]=proof_ring!=nullptr;
}
// The proof pass (cooperative, on the leader's proof stream, a few blocks beside the execution grid): builds every
// range taken and not yet done, oldest first, then returns. The driver launches it when its stream is idle and the
// ring has a range taken and not done (cb_live_term_gpu.py advance_proofs).
extern "C" __global__ void tc_live_sink_row_proof_pass() {
  const parallel::GridGroup g{nullptr};
  auto* ring=proof_ring;
  if (!ring || !proof_board) return;
  for (;;) {
    if (!g.rank()) proof_pass_have=proof_pass::load(ring->taken)!=proof_pass::load(ring->done);
    g.sync();
    if (!proof_pass_have) return;
    const uint32_t done=*reinterpret_cast<volatile uint32_t*>(&ring->done);
    const auto* s=proof_pass::slot(ring,done%ring->depth);
    const SnapProofs src{s,s->k,s->seq,s->count,s->m,s->first,s->root};
    build_row_proofs(g,src);
    g.sync();
    if (!g.rank()) proof_pass::bump(ring->done);
    g.sync();
  }
}
// TEST ONLY (TC_TERM_TEST_ROW_TAMPER=range in the driver): from range `from` on, the reply row of each range's first
// proved row leaves with its notional changed (one bit), after its proof was made: a row the certificate's receipt
// root does not hold. out: [from].
extern "C" __global__ void tc_live_sink_row_tamper(uint32_t from, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (from!=UINT32_MAX && !local.rows) row_tamper_from=from;
  out[0]=row_tamper_from;
}
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
extern "C" __global__ void tc_live_sink_receipt_size(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0] = sizeof(rw::Outbox);
}
extern "C" __global__ void tc_live_sink_receipt_attach(rw::Outbox* target) {
  if (!blockIdx.x && !threadIdx.x && local.queue && !local.rows && !receipts) receipts = target;
}
extern "C" __global__ void tc_live_sink_receipt_shard() {
  if (!blockIdx.x && !threadIdx.x && receipts && !local.rows) witness_sharded = 1;
}
#endif
extern "C" __global__ void tc_live_sink_state_bank(uint32_t mode, unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.queue && mode <= 2) live_state_bank_mode = mode;
  out[0] = live_state_bank_mode;
  out[1] = live_state_bank;
  out[2] = live_state_bank_publications;
  const auto& rs=parallel::wadmit::receipt_stats;
  out[3]=rs.epoch; out[4]=rs.closed; out[5]=rs.inherited_slots;
  out[6]=rs.full; out[7]=rs.partial; out[8]=rs.warm_fallbacks;
}
#if TC_CB_REFINE_RECEIPT_VISIBILITY
extern "C" __global__ void tc_live_receipt_visibility_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  const auto& stats = parallel::wadmit::receipt_visibility_stats;
  out[0] = stats.eligible;
  out[1] = stats.converged;
  out[2] = stats.exact_fallback;
}
#endif
