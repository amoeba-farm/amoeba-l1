#pragma once
#include "../parallel/history_job.cuh"
#if !TC_UNIFIED
// (TC_UNIFIED: the runtime's tentative execution over MarketState copies is not ported; core B does not use it.)
#include "../parallel/tentative_job.cuh"
#endif
#include "../parallel/check_job.cuh"

namespace tc::runtime {
using ReplayJob=parallel::HistoryJob<ROOTS,SESSIONS,HISTORY,BRANCHES,HISTORY>;
using Admission=parallel::QueuedHistoryAdmission<ReplayJob>;
#if !TC_UNIFIED
using ExecutionJob=parallel::TentativeJob<ROOTS,SESSIONS,HISTORY,N>;
using Execution=parallel::QueuedTentativeExecution<ExecutionJob>;
#endif
using CheckJob=parallel::CheckJob<N,HISTORY>;
#if !TC_UNIFIED
enum DispatchPhase : uint32_t {
  DISPATCH_IDLE, VALIDATOR_RX, VALIDATOR_DRIVE, VALIDATOR_RX_WAIT,
  VALIDATOR_DRIVE_WAIT, CLIENT_RX, CLIENT_RX_WAIT, CLIENT_FINISH, DISPATCH_FINISH,
  VALIDATOR_TENTATIVE_WAIT, VALIDATOR_CHECK_WAIT
#if TC_JOBS_BESIDE
  , VALIDATOR_JOIN_WAIT  // a frame that touches what this validator's job beside the lease uses waits for its answer
#endif
};
struct Schedule {
  ReplayJob job;
  ExecutionJob execution;
  // Signature checks on the lanes (parallel/check_job.cuh), and the message
  // the owner's turn holds while they run (not yet consumed from its ring).
  CheckJob check;
  const uint8_t* held;
  uint32_t held_size,held_source;
  uint32_t phase,owner,drained,source,pending_before,requested,threads,blocks;
  uint32_t stop,worker,recovery_valid,recovery_consumed;
  journal::ReadResult recovery_result;
  uint64_t start;
  unsigned long long sm_mask[8];
  uint64_t dispatches,yields,recovery_jobs,validator_jobs,client_jobs;
  // A group of journal records (tc_runtime_step): open from the first record
  // staged in a lease until every owner has had one more turn, or every
  // validator waits for an acknowledgement. staged_now: dispatch's answer.
  uint64_t group_until,group_pad0; // 32 bytes: nothing after moves by 8 (the compiler hazard)
  uint32_t group_open,staged_now,group_pad[2];
  uint64_t edges[HISTORY+1],owners[N+2];
  TC_FN void reset() {
    job.reset();execution.reset();check.reset();held=nullptr;held_size=held_source=0;phase=DISPATCH_IDLE;owner=drained=source=pending_before=requested=threads=blocks=0;
    stop=worker=recovery_valid=recovery_consumed=0;start=0;
    for(auto& n:sm_mask)n=0;
    dispatches=yields=recovery_jobs=validator_jobs=client_jobs=0;group_until=0;group_open=staged_now=0;
    for(unsigned i=0;i<=HISTORY;++i)edges[i]=0;
    for(unsigned i=0;i<N+2;++i)owners[i]=0;
  }
};
#endif  // !TC_UNIFIED
} // namespace tc::runtime
