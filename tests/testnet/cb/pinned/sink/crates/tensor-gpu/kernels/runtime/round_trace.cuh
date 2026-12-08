#pragma once
// Where a consensus round's time goes, as the runtime runs it: a diagnostic
// trace compiled in only with -DTC_ROUND_TIMING.
// Without the macro every hook below is empty and no storage exists, so the
// product kernels are unchanged by this file. Nothing here is read by any rule.
//
// What it records, all on the device's globaltimer (nanoseconds):
// - an event log: step leases and checkpoint launches begun and ended, records
//   staged, outputs published, messages taken in, certificates a leader formed;
// - for each authority owner (validators 0..N-1, the client N), running totals
//   of the time its turns took, and inside them the time spent signing,
//   checking signatures and in grid jobs. Every event carries its owner's
//   totals, so the time between two events splits by difference.
// Only the dispatching lane (rank 0 of tc_runtime_step) counts signing and
// checking: the checkpoint launch, replays and grid workers are not counted.
#include <stdint.h>

#ifdef TC_ROUND_TIMING
namespace tc::trace {
enum Event : uint32_t {
  LEASE_BEGIN = 1, LEASE_END, CHECKPOINT_BEGIN, CHECKPOINT_END, STAGED, PUBLISHED, RECEIVED, FORMED,
  // the demo client's requests made (account, grant, message id, nonce) and its frames switched
  CLIENT_POSTED, CLIENT_SWITCHED,
  // receipts toward the client (docs/receipts.md):
  // a validator's frame switched to the client; a receipt message the client's
  // endpoint completed; a validator's tentative slot holding a new message, or
  // emptied or replaced (erased at a view change, or reused)
  CLIENT_FRAME_IN, CLIENT_MESSAGE, WINDOW_QUEUED, WINDOW_GONE,
  // a validator's follower state changed (held window, audit count, stream), at the end of its turn
  FOLLOW_STATE,
  // the client found a tracked request final (bridge builds, runtime.cu client_finish): slot,
  // the message id's first four bytes (as CLIENT_POSTED's), the %globaltimer when it was queued
  CLIENT_FINAL,
  // A proposal body part's way, three points:
  // BODY_SENT: the sender's endpoint posted the last frame of a body-part message's first attempt to one
  //   destination (owner sender, sub destination, aux the message id's first four bytes, view the part's
  //   header hash's first four bytes << 32 | its index);
  // BODY_BRIDGE: this process's card took from the bridge's inbound ring a message's last-indexed frame of a
  //   message over 8 KB (owner destination, sub source, aux the id's first four bytes, view the bridge's
  //   CLOCK_REALTIME receive stamp in ns, 0 without the stamping bridge, libudp_bridge_stamp.so);
  // BODY_TAKEN: a receiver's endpoint completed a body-part message (owner receiver, sub source, aux the id's
  //   first four bytes, view as BODY_SENT's).
  BODY_SENT, BODY_BRIDGE, BODY_TAKEN,
  // A job's way (TC_JOBS_SLOTS): posted by the lane, claimed and READY in its job
  // kernel, taken by the lane (owner the validator, sub the job kind, aux the slot: 0 the other slot, 1 the intake slot)
  JOB_POSTED, JOB_CLAIMED, JOB_READY, JOB_TAKEN,
  // A follower's take-in (section 10): its vote gate on a proposal (sub: G_PASS 0 / G_HELD 1 / G_REFUSED 2, view the
  // node's view), and each reference part taken into a node's assembly (sub: parts held so far, view the node's view)
  GATE, REF_TAKEN,
  // A small protocol frame (lane 0, under 600 bytes) through the bridge (section 10.4): posted to the outbound ring by the
  // sending card (owner source, sub destination, aux the message id's first four bytes) and moved from the inbound ring into
  // a receive queue by the receiving card (owner destination, sub source, aux the same)
  WIRE_OUT, WIRE_IN,
  // Availability promises (TC_CORE_B_AVAIL): sub the step (0 made at intake,
  // 1 posted for signing, 2 signed, 3 sent, 4 taken by a receiver, 5 verified there, 6 added to a tally, 7 a proposal
  // passed over the batch for want of promises, 8 the TEST gateway starts a client batch to the validator, 9 its last frame delivered: view its first backlog index), aux the kept root's first four bytes, view: the sequence (0-3), the
  // signer (4, 5), signer | weight << 8 (6), the tally's weight (7). Owner: the validator that did the step.
  AVAIL,
  // The chained leader's propose (core_b.cuh), logged when its outcome changes (sub the reason, view the view):
  // 1 own SETTLE out, 2 another copy in flight, 3 nothing to propose, 4 the batch slot busy for LEADCOPY, 5 ORDER busy,
  // 6 no carried result, 7 LEADCOPY queued, 8 ORDER queued, 9 node ready, 10 refused; from actor.cuh: 11 drive reached the
  // leader's propose, 12 coreb_base took the basis and leads the view, 13 its basis node not held (fetched), 14 the basis
  // off the committed node, 15 key not in force; drive's early returns: 16 a record or output pending, 17 a window rerun,
  // 19 reached coreb_base, 20 not the expected leader there, 21 a held proposal fed again, 22 the batch step not done,
  // 23 a wire refeed, 24 the intake flush, 25 catch-up, 26 drive entered, 27 (runtime.cu) a frame held for its own job
  PROPOSE,
  // A lane's reason, logged when it changes (owner the validator, sub the site, aux the code):
  // site 1 core B propose's return, 2 the intake slot's post (bits: 1 compaction note pending, 2 a decided node waits for
  // execution, 4 SETTLE/CBEXEC out, 8 the intake slot busy, 16 a whole batch waits), 3 the TEST gateway's offer under
  // TC_ORDER_RING (0 offered, 1 refused for pool room, 2 for ring room, 3 window used up or nothing left, 4 sessions not
  // decided, 5 every built buffer pinned), 4 the actor's drive at core B's proposal (0 propose called, 1 not this view's
  // leader yet, 2 proposed in this view, 3 the high certificate's node not held), 5 the turn's start (1 waits for the
  // lease's own checkpoint signing, 0 not)
  WHY
};
enum Span : uint32_t { SIGNING, CHECKING, SPANS };
constexpr uint32_t OWNERS = 8, CAPACITY = 1u << 19;
struct Entry {
  uint64_t ns;
  uint32_t event, owner, sub, aux;
  uint64_t view, turn, sign, check, job;
};
static_assert(sizeof(Entry) % 16 == 0, "trace entry");
// phase[o][p]: time owner o's turns spent in dispatch phase p (runtime
// DispatchPhase, at the call's start), and how many calls.
constexpr uint32_t PHASES = 16;
struct Totals { uint64_t turn[OWNERS], job[OWNERS], span[SPANS][OWNERS], phase[OWNERS][PHASES], calls[OWNERS][PHASES]; };
__device__ Entry entries[CAPACITY];
__device__ unsigned long long count;
__device__ Totals totals;
// The owner whose turn rank 0 is running, or OWNERS outside a turn.
__device__ uint32_t current = OWNERS;
__device__ uint32_t depth;
__device__ uint64_t opened;
__device__ inline uint64_t now() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ inline bool dispatching() { return current < OWNERS && !blockIdx.x && !threadIdx.x; }
__device__ inline void log(uint32_t event, uint32_t owner, uint32_t sub = 0, uint32_t aux = 0, uint64_t view = 0) {
  auto at = atomicAdd(&count, 1ull);
  if (at >= CAPACITY) return;
  auto& e = entries[at]; e.ns = now(); e.event = event; e.owner = owner; e.sub = sub; e.aux = aux; e.view = view;
  auto o = owner < OWNERS ? owner : 0;
  e.turn = totals.turn[o]; e.job = totals.job[o]; e.sign = totals.span[SIGNING][o]; e.check = totals.span[CHECKING][o];
}
__device__ uint32_t why_last[OWNERS][8];
__device__ inline void why(uint32_t owner, uint32_t site, uint32_t code) {
  const uint32_t o = owner < OWNERS ? owner : 0, k = site & 7;
  if (why_last[o][k] == code + 1) return;
  why_last[o][k] = code + 1; log(WHY, owner, site, code);
}
// The outermost signing or checking call on the dispatching lane is timed;
// what it calls (sign_vote's own check of its signature) counts with it.
struct Scope {
  uint32_t kind, on;
  __device__ explicit Scope(uint32_t k) : kind(k), on(dispatching()) { if (on && !depth++) opened = now(); }
  __device__ ~Scope() { if (on && !--depth) totals.span[kind][current] += now() - opened; }
};
} // namespace tc::trace
#define TC_ROUND_SPAN(kind) ::tc::trace::Scope tc_round_scope_{::tc::trace::kind}
#define TC_WHY(owner, site, code) ::tc::trace::why((owner), (site), (code))
#else
#ifdef TC_DECISION_TIME
// The decision-time build (decision_time.cuh) owns these span points instead.
#include "decision_time.cuh"
#define TC_ROUND_SPAN(kind) TC_DT_SPAN(kind)
#else
#define TC_ROUND_SPAN(kind)
#endif
#define TC_WHY(owner, site, code) ((void)0)
#endif
