#include <cuda/atomic>
// A public-key-only execution listener loaded alongside one funded UDP
// validator. All data-dependent authorization and queue progression is GPU
// owned. Input request bytes remain pinned in the other module until copied.
#define TC_CB_TERM_SHADOW_WIRE 1
// Ten state banks: the public state plus up to nine executions ahead of it stay
// intact, so a losing private range can be discarded (private_prefix_sink.cuh).
// The outbox already bounds the private lead to OUTBOX_SLOTS - 1 = 7 ranges.
#if TC_CB_100K_SCALE
#define TC_CB_SLIM_LIVE_SINK 1
// This listener materializes every execution input into frames[0]. Speculation,
// private replay and ordinary execution join the grid before reusing that bank.
#if TC_CB_FROZEN_TRADE_FACTS && !TC_CB_INTAKE_PREVERIFY && !TC_CB_EXEC_AHEAD_AUTH && !TC_CB_EXEC_LEGACY
#define TC_CB_FRAME_FACTS 1
#endif
#endif
#ifndef TC_CB_STATE_BANKS
#if TC_CB_100K_SCALE
#define TC_CB_STATE_BANKS 3
#else
#define TC_CB_STATE_BANKS 10
#endif
#endif
#include "../crates/tensor-gpu/kernels/runtime/genesis.cuh"
#include "../crates/tensor-gpu/kernels/protocol/actor.cuh"
#include "../crates/tensor-gpu/kernels/runtime/schedule.cuh"
#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION
#include "../crates/tensor-gpu/kernels/protocol/core_b_tree_tiles.cuh"
#endif
#include "../crates/tensor-gpu/kernels/protocol/core_b_exec.cuh"
#include "../crates/tensor-gpu/kernels/protocol/core_b_term_execution.cuh"
#include "../crates/tensor-gpu/kernels/protocol/core_b_term_verify.cuh"
#include "../crates/tensor-gpu/kernels/protocol/core_b_term_wire.cuh"
#if TC_CB_100K_SCALE
#include "../crates/tensor-gpu/kernels/protocol/market_compress.cuh"
#endif
#include "core_b_live_mailbox.cuh"
#include "core_b_result_board.cuh"
#if TC_CB_ROW_PROOFS
#if !TC_CB_TERM_EXTERNAL_API
#error "row proofs are for the external API's replies"
#endif
#include "core_b_row_proofs.cuh"
#endif
#if TC_CB_TERM_EXTERNAL_API
#include "core_b_external_api.cuh"
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
#include "core_b_live_receipt_transport.cuh"
#endif

using namespace tc;
using namespace tc::consensus;
using namespace tc::consensus::coreb;
namespace mb=tc::consensus::coreb::live_mailbox;
namespace {
#include "core_b_live_sink/globals.cuh"
#if TC_MARKET_TRANSFER
#include "core_b_transfer_journal.cuh"
#endif
template<typename R> TC_FN void publish_result(uint32_t index, const R& row) {
  if (!results_board) return;
  auto& slot=results_board->slots[index%rb::SLOTS];
  slot.position=row.ordered;
  copy32(slot.node,row.node); copy32(slot.state_root,row.state_root); copy32(slot.receipt_root,row.receipt_root);
  if (index>=result_fault_from) { slot.state_root[0]^=1; ++result_faulted; }
  __threadfence();
  atomicExch(&slot.stamp,index+1);
  atomicMax(&results_board->produced,index+1);
}
#if TC_CB_TERM_EXTERNAL_API
namespace api=external_api;
__device__ api::Outbox* api_results;
// A multi-range certificate can outlive the staging tree. Keep just its
// compact reply roots, so reloading a body never rehashes its requests.
__device__ uint8_t checked_groups[mb::RANGES][api::BODY_REPLY_GROUPS][32];
#if TC_CB_API_PRODUCED_WAKE
__device__ uint64_t* api_produced_notice;
#endif

#if TC_CB_ROW_PROOFS
__device__ void proof_promote(uint32_t k);  // row proofs: range k's replies are released (below)
#endif
// The reply launcher may observe this hint. Its GPU kernel independently
// checks the checked COMMIT cursor, the outbox cursor and ring space.
TC_FN void publish_api_results(uint32_t produced) {
#if TC_CB_ROW_PROOFS
  if (produced) proof_promote(produced-1);  // its proofs go on the board now if they are built (before produced)
#endif
  __threadfence();
  atomicExch(&api_results->produced, produced);
#if TC_CB_API_PRODUCED_WAKE
  if (api_produced_notice)
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::
                 "l"(api_produced_notice), "l"(uint64_t(produced)) : "memory");
#endif
}

#if TC_CB_API_PRODUCED_WAKE
extern "C" __global__ void tc_live_sink_api_produced_notice(uint64_t* address, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  const bool bind = local.queue && !local.role && !local.rows && !api_produced_notice &&
                    address && !(reinterpret_cast<uintptr_t>(address) & 63);
  if (bind) api_produced_notice = address;
  *result = bind;
}
#endif

#if TC_CB_ROW_PROOFS
#include "core_b_live_sink/row_proofs_state.cuh"
#include "core_b_proof_pass_row.cuh"
#include "core_b_live_sink/row_proofs_build.cuh"
#endif

TC_FN void reply_group(uint32_t bank, uint32_t count, uint32_t first, uint8_t* out) {
  if (verified_body_groups[bank]) copy32(out, leaves[first / api::BODY_REPLY_ROWS]);
  else window_range(leaves, nodes, count, first, min(api::BODY_REPLY_ROWS, count-first), out);
}
template<typename G> TC_FN void copy_api_results(G g, uint32_t index, uint32_t bank, bool multi = false) {
  const auto& job=tc_cb_exec;
  if (!api_results || job.stop || !job.out.result.valid) return;
  const auth::Request* requests=job.in.events;
  auto& result=api_results->ranges[index%api::OUTBOX_SLOTS];
  const bool body_groups=api_results->compact_body_replies;
  for (uint32_t i=g.rank(); i<job.in.count; i+=g.size()) {
    // The range's first raw identity still authenticates repair requests.
    if (body_groups && i) api::capture_fields(result.records[i],workload.admissions[i],workload.results[i]);
    else api::capture(result.records[i],requests[i],workload.admissions[i],workload.results[i]);
  }
  if (body_groups) {
    // The normal materializer built these levels and checked its body seal.
    // The same private frame bank is held until the execution turn retires.
    const uint32_t count=job.in.count;
    static_assert(api::BODY_REPLY_ROWS == mb::REPLY_ROWS);
    for (uint32_t first=g.rank()*api::BODY_REPLY_ROWS;first<count;first+=g.size()*api::BODY_REPLY_ROWS) {
      const uint32_t group=first/api::BODY_REPLY_ROWS;
      if (multi) copy32(result.body_groups[group], checked_groups[bank][group]);
      else reply_group(bank, count, first, result.body_groups[group]);
    }
  }
#if TC_CB_ROW_PROOFS
  if (proof_board) {
    g.sync();
    if (proof_ring) snapshot_row_proofs(g,index);  // the pass builds them off this path
    else {
      LiveProofs src{index,0,job.in.count,uint32_t(job.out.result.applied),job.parent_executed+1,
                     job.out.result.receipt_root,requests};
      if (!g.rank()) src.seq=proof_begin(index);  // (rank 0 alone reads it)
      build_row_proofs(g,src);
    }
  }
#endif
}
#endif
#include "core_b_live_sink/materialize.cuh"
}

#include "core_b_live_parallel_bodies.cuh"

#include "core_b_live_sink/attach_kernels.cuh"
#if TC_CB_100K_SCALE
TC_FN bool market_quiescent() {
  const auto& lane=tc_cb[local.role];
  if(lane.q_live || lane.exec_busy || batch::tc_batch.phase!=batch::EMPTY ||
     local.queue->items[local.consumed%mb::SLOTS].phase==mb::CHECKED) return false;
#if TC_CB_TERM_EAGER_EXEC
  if(local.private_mode && local.private_rows!=local.rows) return false;
#endif
  return true;
}
TC_FN void reset_market_scratch();
#include "core_b_market_pager.cuh"
extern "C" __global__ void tc_live_sink_bind_hot_slot(uint32_t i,void* ptr,uint64_t bytes,uint64_t* out) {
  if(blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if(i>=HOT_MARKET_SLOTS || hot_slots[i].state || bytes!=sizeof(XT::State) ||
     !cmp::aligned_ptr(ptr) || storage_used(ptr,bytes)) return;
  hot_slots[i]={static_cast<XT::State*>(ptr),NIL}; out[0]=1;
}
extern "C" __global__ void tc_live_sink_bind_compressed_market(uint32_t slot,uint32_t id,void* buf,uint64_t cap,uint64_t* out) {
  if(blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if(!buf && !cap) { out[1]=sizeof(cmp::Header); out[2]=MAX_MARKETS; out[3]=HOT_MARKET_SLOTS; return; }
  if(slot>=MAX_MARKETS || !cmp::aligned_ptr(buf) || cap<sizeof(cmp::Header) || storage_used(buf,cap)) return;
  auto& m=market_slots[slot];
  if(m.paged) { // Replace/grow a caller-owned allocation between launches.
    if(m.market_id!=id || cap<m.compressed_len) return;
    memcpy(buf,m.compressed_buf,m.compressed_len);
  } else {
    if(m.committed_state || m.active) return;
    m.resident_hot=NIL;
    if(!slot && !local.queue) {
      unsigned hot=choose_hot();
      if(hot==NIL) return;
      hot_slots[hot].owner=0; m.resident_hot=hot;
      invalidate_checked_book();
      validator.stream_candidate_ptr=m.committed_state=hot_slots[hot].state;
      MARKET=id;
    }
  }
  m.paged=true; m.market_id=id; m.compressed_buf=buf; m.compressed_cap=cap; out[0]=1;
}
#endif

#include "core_b_live_sink/market_slots.cuh"

#if TC_RELIST
#include "core_b_live_sink/relist.cuh"
#endif
#include "core_b_live_sink/authority.cuh"
#if TC_UNIFIED
#if !(defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING)
#error "the unified engine's sink opens from a service opening (contract 14.2: TC_TRAFFIC_ROOTS, TC_SERVICE_OPENING)"
#endif
// The unified engine's term words (contract 14: the opening's engine part, the export, the opening digest's engine
// part, the checkpoint block): one source the init, the readback, the term end and the checkpoint layout use.
#include "core_b_unified.cuh"
// The adoption (contract 16): the record an adoption term's opening check takes (tc_live_sink_adoption).
#include "core_b_adoption.cuh"
#endif
// The spot chain's terminal term end (contract 16.2: tc_live_sink_end_terminal signs the opening of the unified chain
// that adopts it). OFF by default and in every current profile; with 0 nothing below changes.
#ifndef TC_SPOT_TERMINAL
#define TC_SPOT_TERMINAL 0
#endif
#if TC_SPOT_TERMINAL && !(TC_SPOT && defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING)
#error "TC_SPOT_TERMINAL is a spot sink's with the service opening (TC_SPOT, TC_TRAFFIC_ROOTS, TC_SERVICE_OPENING)"
#endif

#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
// ---- The term-end statement and the opening check (docs/runtime.md) ----
// At a term's end (clean or not) each validator signs, on its card with its hot key (receipts purpose), over
//   "amoeba/tensor/term-end/v1" (zero-padded to 32) || chain id (32) || term genesis (32) || end position (u64 LE)
//   || end node (32) || export hash (32) || root-keys digest (32) || next validator set (32)          (232 bytes)
// where the end is the last executed range (its anchor: position counts the term's ordered requests), the export
// hash is the next term's opening hash (service/genesis.py opening_hash) of this validator's committed state, and
// the root-keys digest commits to every account slot's Falcon key as it stands (the genesis keys and those an
// OPEN installed); the next validator set is the hash of the next term's committee (each validator's Falcon public
// key and weight, validator_set below), so a validator that lost its key (memory-only keys) rejoins with a fresh
// one admitted by the others' quorum. This sink computes the four (tc_live_sink_end_fields); the ordering module, which holds the hot
// key, signs them (core_b_result_certificate.cuh tc_term_end_sign). The next term's sink opens only once
// tc_live_sink_check_opening has verified, here on the card, that its opening is a state a consensus quorum by
// weight of the previous term's validators signed: the opening hash it recomputes from what it loaded equals the
// signed one and the one its configuration's network field commits to (with the previous genesis and the end
// anchor), the root keys it was given equal the signed digest, this genesis's committee is the signed next set,
// and the signatures verify under the previous term's hot keys, whose grants it checks against the previous
// committee's keys (carried in the proof) and the previous genesis id, with the previous weights' quorum.
// A base-format build signs a transfer activation at a term end (activation::append); a transfer build signs a
// registry upgrade there (activation::upgrade). Both take the registry through the same `activate` input.
#if TC_COLLATERAL && TC_FORMAT_B && !TC_TEST_FAUCET && !TC_SPOT && !TC_UNIFIED
#include "core_b_transfer_activation.cuh"
#define TC_CAN_ACTIVATE_TRANSFER 1
#endif
#if TC_SPOT
// The spot market's term end (the export's market words, the grid's roll, the rolled opening's digest): one source,
// checked on the host against spot_state.py (tests/spot_engine.cu, traffic/spot_fuzz.py). No shared USDC registry to
// activate on a spot chain.
#include "core_b_spot.cuh"
#if TC_SPOT_TERMINAL
#include "core_b_adoption.cuh"
#include "core_b_spot_adopt.cuh"
#endif
#endif
#include "core_b_live_sink/term_end.cuh"
#endif

#include "core_b_live_sink/opening_check.cuh"

#if TC_MARKET_TRANSFER
#if !TC_SERVICE_OPENING || !defined(TC_TRAFFIC_ROOTS) || TC_TEST_FAUCET || !TC_CB_TEST_STATE_BANK
#error "transfers need a funded service opening and banked execution without a faucet"
#endif
#include "core_b_transfer_open.cuh"
#endif
#include "core_b_live_sink/init.cuh"

#include "core_b_live_sink/accept_execute.cuh"

#if TC_CB_TERM_EAGER_EXEC
#if TC_CB_TERM_EXTERNAL_API
#include "private_prefix_sink.cuh"
#endif
#if TC_CB_INGRESS_AUTH
#include "ingress_auth_registry.cuh"
#endif
#include "core_b_live_sink/checkpoint.cuh"
#include "core_b_live_sink/pipeline.cuh"
#endif

#include "core_b_live_sink/readback_kernels.cuh"
#if TC_COLLATERAL && TC_FORMAT_B && TC_CB_TERM_EAGER_EXEC
// The bridge board's sink half (docs/bridge.md).
#if TC_MARKET_TRANSFER
#include "core_b_transfer_replay.cuh"
#endif
#include "core_b_bridge_sink.cuh"
#endif
#if TC_WORM_VIEW
#include "core_b_worm_view.cuh"
#endif
#if TC_WORM_GUARD
#include "core_b_worm_guard.cuh"
#endif
#if TC_WORM_VM
#if TC_UNIFIED_WORM_VM
#include "core_b_worm_vm_unified.cuh"   // the engine's bank (stage 2b)
#else
#include "core_b_worm_vm.cuh"
#endif
#endif
