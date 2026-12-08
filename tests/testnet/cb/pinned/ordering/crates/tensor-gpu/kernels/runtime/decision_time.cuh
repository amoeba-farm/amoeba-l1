#pragma once
// Where the time of a decision goes: a
// test-only measurement compiled in only with -DTC_DECISION_TIME. Without the
// macro this file is never included (round_trace.cuh includes it under the
// macro), so the product kernels preprocess exactly as before. Nothing here is
// read by any rule, and no state the chain reads is touched: the counters are
// device globals of their own, plain 64-bit scalars indexed by scalars (no
// local arrays: the CUDA 12.8/12.9 stack-slot hazard).
//
// What it counts, in clock64 cycles of the dispatching lane (block 0, thread 0
// of tc_runtime_step) and of rank 0 around each grid-wide job:
// - every dispatch() call's cycles, split EXCLUSIVELY by kind of work: a span
//   opened inside another charges its own cycles to its kind and the outer
//   kind resumes when it closes, so the kinds of one owner add up exactly to
//   that owner's dispatch cycles;
// - grid-wide jobs by worker (history/admission, execution, signature checks,
//   signing in the lease);
// - turns that made progress against turns that made none (no frame received,
//   accepted or rejected, no event executed, no frame moved by the switch,
//   nothing staged): the polling with nothing to do;
// - per lease: its cycles, dispatch and job cycles, turns, empty-turn cycles,
//   each owner's cycles, and what ended it (budget, record group, error).
// It cannot run with TC_ROUND_TIMING (one owner of TC_ROUND_SPAN at a time).
#include <stdint.h>
#ifdef TC_ROUND_TIMING
#error "TC_DECISION_TIME and TC_ROUND_TIMING are separate diagnostic builds"
#endif

namespace tc::dtime {
enum Kind : uint32_t {
  OTHER,        // dispatch's own logic outside every span below (phase steps, ring checks)
  SIG_CHECK,    // signature verification on the dispatching lane (the TC_ROUND_SPAN(CHECKING) points)
  SIGNING,      // signing on the dispatching lane (TC_ROUND_SPAN(SIGNING) points)
  RX,           // taking a frame from the receive ring, queueing its signature precheck
  MSG_REQUEST,  // accept_message of a request (admission into intake)
  MSG_VOTE,     // accept_message of a vote or a timeout report (certificate building)
  MSG_COMMAND,  // accept_message of a proposal, certificate or decision
  RECEIPT,      // receipts: receipt messages taken in, held windows rerun, windows emitted
  MSG_OTHER,    // accept_message of anything else (checkpoints, fetches, finals)
  INTAKE,       // intake_flush: requests checked and pooled
  EXECUTION,    // advance_window / finish_tentative: the scalar driving of execution
  STAGE,        // actor_stage: the consensus state machine and its journal record
  PROPOSE,      // make_node: the proposal's node, its state root and id
  OUTPUT,       // resume_output, publish_output, synchronize_view
  CHECKPOINT,   // checkpoint hand-over and taking checkpoints in
  TX,           // send_all, switch_all, switch_checkpoints: posting and the simulated switch
  CLIENT,       // the client endpoint's receive, admit and finish
  RIG,          // the load source offering requests (test rig, not chain work)
  DRIVE,        // drive()'s own logic outside the spans above
  JOURNAL,      // actor_slot: the held certificate's slot
  AUDIT,        // S5b: the arrival-order audit of a receipt (actor.cuh audit_late, audit_from_history)
#if defined(TC_BATCH_PATH) && TC_BATCH_PATH
  INTAKE_BATCH, // the batch path's lane work a batch: its job queued, its answers taken (protocol/batch_intake.cuh)
#if defined(TC_S5C_DIAG) && TC_S5C_DIAG
#error "the batch path's decision-time kind sits where the S5c diagnostic kinds begin: one or the other"
#endif
#endif
#if defined(TC_S5C_DIAG) && TC_S5C_DIAG
  CMD_CLEAR,    // S5c diagnostic: zero_fill of a Command (replica.cuh)
  CMD_COPY,     // S5c diagnostic: command_copy (replica.cuh, actor.cuh)
  HIST_COPY,    // S5c diagnostic: a history entry's state copied from its parent, entries moved (history.cuh)
  POOL_SCAN,    // S5c diagnostic: work_pending's pass over the pool (actor.cuh)
#if defined(TC_S5C_DIAG_RECEIPT) && TC_S5C_DIAG_RECEIPT
  WIN_OWN,      // S5c diagnostic: accept_window's own work (decode, leaf hashes, the loop), its calls apart
  RCPT_CHECKS,  // S5c diagnostic: take_receipt from its term checks to the base (verify_prepare's checking apart)
  RCPT_TAIL,    // S5c diagnostic: take_receipt from follow_proposal on (compare, gap, finish; nested spans apart)
  RCPT_FOLLOW,  // S5c diagnostic: follow_proposal (the stream taken up at a proposal)
  HIST_SCAN,    // S5c diagnostic: audit_from_history from its holder search on (scans and the audit)
#endif
#endif
  KINDS,
  CHECKING = SIG_CHECK // the name round_trace.cuh's span points use
};
constexpr uint32_t OWNERS = 8, PHASES = 16, WORKERS = 5, STAGED_KINDS = 32, ROWS = 8192, ROW_WORDS = 16;
// End of a lease (row word 5).
enum End : uint32_t { END_NONE, END_BUDGET, END_GROUP, END_ERROR, END_STOPPED };
struct Totals {
  uint64_t kind[OWNERS][KINDS], kind_calls[OWNERS][KINDS];
  uint64_t phase[OWNERS][PHASES], phase_calls[OWNERS][PHASES];
  uint64_t job[OWNERS][WORKERS], job_calls[OWNERS][WORKERS];
  // turns with progress / without; their cycles (dispatch + jobs inside the turn)
  uint64_t turns_busy[OWNERS], turns_empty[OWNERS], busy_cycles[OWNERS], empty_cycles[OWNERS];
  // IDLE calls that did not start a turn (checkpoint hand-over waiting)
  uint64_t handoff_waits[OWNERS], handoff_wait_cycles[OWNERS];
  // commands staged (actor_stage answered STAGED), by owner and command kind
  uint64_t staged[OWNERS][STAGED_KINDS];
  // messages taken in, by owner and kind (MSG_* and RECEIPT)
  uint64_t messages[OWNERS][KINDS];
  // leases: count, cycles, dispatch cycles, job cycles, turns, ends by reason
  uint64_t leases, lease_cycles, lease_dispatch, lease_jobs, lease_turns, ends[8];
  uint64_t spans; // spans opened on the dispatching lane (the instrumentation's own count)
};
__device__ Totals totals;
// Per lease: 0 cycles, 1 dispatch cycles, 2 job cycles, 3 turns ended, 4 empty-turn
// cycles, 5 end reason, 6 records group open at end, 7 spans, 8..12 owners 0..4 cycles
// (dispatch + jobs), 13 load offered (rig) cycles, 14..15 spare.
__device__ uint64_t rows[ROWS][ROW_WORDS];
// The dispatching lane's span state (only it writes these).
__device__ uint32_t active, current = OWNERS, kind;
__device__ uint64_t mark, grid_id;
// The turn in progress: its owner, cycles so far, and its progress signature.
__device__ uint32_t turn_owner = OWNERS, turn_open;
__device__ uint64_t turn_cycles, turn_signature;
// This lease's running sums.
__device__ uint32_t end_reason;
__device__ uint64_t lease_start, lease_dispatch, lease_jobs, lease_turns, lease_empty, lease_spans, lease_rig, lease_owner[OWNERS];

__device__ inline uint64_t gridid() { uint64_t g; asm volatile("mov.u64 %0, %%gridid;" : "=l"(g)); return g; }
__device__ inline bool dispatching() { return active && !blockIdx.x && !threadIdx.x && gridid() == grid_id; }
__device__ inline void charge(uint64_t t) {
  const uint32_t o = current < OWNERS ? current : OWNERS - 1;
  totals.kind[o][kind] += t - mark; if (kind == RIG) lease_rig += t - mark;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  if (kind == OTHER) { ::tc::lane::other_ph[o][::tc::lane::phase_now & 15][0] += t - mark; ++::tc::lane::other_ph[o][::tc::lane::phase_now & 15][1]; }
#endif
  mark = t;
}
// One kind of work on the dispatching lane, exclusive of the spans it opens.
struct Span {
  uint32_t saved, on;
  __device__ explicit Span(uint32_t k) : saved(0), on(dispatching()) {
    if (!on) return;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    const uint64_t t = clock64(); charge(t); saved = kind; kind = k; ::tc::lane::kind_now = kind;
#else
    const uint64_t t = clock64(); charge(t); saved = kind; kind = k;
#endif
    const uint32_t o = current < OWNERS ? current : OWNERS - 1;
    ++totals.kind_calls[o][k]; ++totals.spans; ++lease_spans;
  }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  __device__ ~Span() { if (on) { charge(clock64()); kind = saved; ::tc::lane::kind_now = kind; } }
#else
  __device__ ~Span() { if (on) { charge(clock64()); kind = saved; } }
#endif
};
// A dispatch() call: opened and closed by rank 0 of tc_runtime_step.
__device__ inline void call_begin(uint32_t owner, uint64_t began) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  current = owner; kind = OTHER; mark = began; active = 1; ::tc::lane::kind_now = kind;
#else
  current = owner; kind = OTHER; mark = began; active = 1;
#endif
}
__device__ inline uint64_t call_end(uint64_t began, uint32_t phase) {
  const uint64_t t = clock64(); charge(t); active = 0;
  const uint32_t o = current < OWNERS ? current : OWNERS - 1;
  const uint64_t spent = t - began; const uint32_t p = phase < PHASES ? phase : PHASES - 1;
  totals.phase[o][p] += spent; ++totals.phase_calls[o][p];
  lease_dispatch += spent; lease_owner[o] += spent;
  current = OWNERS;
  return spent;
}
__device__ inline void job_end(uint32_t owner, uint32_t worker, uint64_t spent) {
  const uint32_t o = owner < OWNERS ? owner : OWNERS - 1, w = worker < WORKERS ? worker : 0;
  totals.job[o][w] += spent; ++totals.job_calls[o][w];
  lease_jobs += spent; lease_owner[o] += spent;
}
__device__ inline void message(uint32_t k) {
  if (!dispatching()) return;
  const uint32_t o = current < OWNERS ? current : OWNERS - 1;
  ++totals.messages[o][k < KINDS ? k : MSG_OTHER];
}
__device__ inline void staged(uint32_t command, bool yes) {
  if (!yes || !dispatching()) return;
  const uint32_t o = current < OWNERS ? current : OWNERS - 1;
  ++totals.staged[o][command < STAGED_KINDS ? command : STAGED_KINDS - 1];
}
// A lease begins (rank 0, before its first barrier).
__device__ inline void lease_begin() {
  grid_id = gridid(); lease_start = clock64(); end_reason = END_NONE;
  lease_dispatch = lease_jobs = lease_turns = lease_empty = lease_spans = lease_rig = 0;
  for (uint32_t o = 0; o < OWNERS; ++o) lease_owner[o] = 0;
}
__device__ inline void lease_end(uint32_t end, uint32_t group_open) {
  const uint64_t cycles = clock64() - lease_start;
  const uint64_t i = totals.leases++;
  totals.lease_cycles += cycles; totals.lease_dispatch += lease_dispatch; totals.lease_jobs += lease_jobs;
  totals.lease_turns += lease_turns; ++totals.ends[end < 8 ? end : 0];
  if (i < ROWS) {
    rows[i][0] = cycles; rows[i][1] = lease_dispatch; rows[i][2] = lease_jobs; rows[i][3] = lease_turns;
    rows[i][4] = lease_empty; rows[i][5] = end; rows[i][6] = group_open; rows[i][7] = lease_spans;
    for (uint32_t o = 0; o < 5; ++o) rows[i][8 + o] = lease_owner[o];
    rows[i][13] = lease_rig;
  }
}
// The turn's progress: a turn begins with this signature and ends comparing it.
__device__ inline void turn_begin(uint32_t owner, uint64_t signature) {
  turn_owner = owner; turn_open = 1; turn_cycles = 0; turn_signature = signature;
}
__device__ inline void turn_add(uint64_t spent) { if (turn_open) turn_cycles += spent; }
__device__ inline void turn_end(uint64_t signature, bool staged_now) {
  if (!turn_open) return;
  const uint32_t o = turn_owner < OWNERS ? turn_owner : OWNERS - 1;
  if (signature == turn_signature && !staged_now) { ++totals.turns_empty[o]; totals.empty_cycles[o] += turn_cycles; lease_empty += turn_cycles; }
  else { ++totals.turns_busy[o]; totals.busy_cycles[o] += turn_cycles; }
  ++lease_turns; turn_open = 0; turn_owner = OWNERS;
}
__device__ inline void handoff_wait(uint32_t owner, uint64_t spent) {
  const uint32_t o = owner < OWNERS ? owner : OWNERS - 1;
  ++totals.handoff_waits[o]; totals.handoff_wait_cycles[o] += spent;
}
} // namespace tc::dtime
#define TC_DT_JOIN2(a, b) a##b
#define TC_DT_JOIN(a, b) TC_DT_JOIN2(a, b)
#define TC_DT_SPAN(k) ::tc::dtime::Span TC_DT_JOIN(tc_dt_span_, __LINE__){::tc::dtime::k}
#define TC_DT_SPAN_KIND(expr) ::tc::dtime::Span TC_DT_JOIN(tc_dt_span_, __LINE__){(expr)}
