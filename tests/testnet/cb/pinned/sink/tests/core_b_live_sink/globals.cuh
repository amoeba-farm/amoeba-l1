// Part of core_b_live_sink.cu, included only from there, in order (inside its anonymous namespace).
// Holds: the module's sizes and switches, Row and Local (the sink's own bookkeeping), the validator,
// committee and scratch globals, and the result board's globals.

#ifndef TC_SERVICE_MARKET
#define TC_SERVICE_MARKET 7  // service mode's market; v12 also sets it at run time (TC_TERM_MARKET_ID)
#endif
constexpr uint32_t N=4;
__device__ uint32_t MARKET = TC_SERVICE_MARKET;
#if TC_CB_TERM_EXTENDED_CORPUS
constexpr uint32_t RECORD_LIMIT=2049;
#elif TC_CB_TERM_LONG_CORPUS
constexpr uint32_t RECORD_LIMIT=513;
#else
constexpr uint32_t RECORD_LIMIT=129;
#endif
// Ranges as a ring (docs/runtime.md): with TC_CB_TERM_RANGE_RING a term has no range count, so
// the per-row arrays keep the latest RECORD_LIMIT rows (row i in i % RECORD_LIMIT). Without it they are the
// plain arrays, and a term stops at RECORD_LIMIT rows as before.
#ifndef TC_CB_TERM_RANGE_RING
#define TC_CB_TERM_RANGE_RING 0
#endif
#if TC_CB_TERM_RANGE_RING
template <class T> struct RowRing {
  T data[RECORD_LIMIT];
  __device__ __forceinline__ T& operator[](uint32_t i) { return data[i % RECORD_LIMIT]; }
  __device__ __forceinline__ const T& operator[](uint32_t i) const { return data[i % RECORD_LIMIT]; }
};
// Rows [from, from + n) contiguously: in place unless they wrap, else copied to scratch (identical writes from
// every lane of a warp are harmless; the caller syncs before reading).
template <class T>
__device__ __forceinline__ const T* row_span(const RowRing<T>& a, uint32_t from, uint32_t n, T* scratch) {
  const uint32_t s = from % RECORD_LIMIT;
  if (s + n <= RECORD_LIMIT) return a.data + s;
  for (uint32_t i = 0; i < n; ++i) scratch[i] = a[from + i];
  return scratch;
}
#else
template <class T> using RowRing = T[RECORD_LIMIT];
template <class T, size_t S>
__device__ __forceinline__ const T* row_span(const T (&a)[S], uint32_t from, uint32_t, T*) { return a + from; }
#endif
#if TC_CB_100K_SCALE
// Lightweight multi-market-ready live-sink actor: shared external Genesis<R> pointer
// (allocated once per GPU and shared with ordering) and dynamically bound per-market
// State pointer (MarketSlot pool), avoiding static duplication in VRAM.
template<uint32_t R, uint32_t S, uint32_t H, uint32_t NV> struct LiveActor {
  static constexpr uint32_t ROOTS_ = R, SESSIONS_ = S, BRANCHES_ = 1, N_ = NV;
  using StateType = auth::State<R,S,H>;
  auth::Genesis<R>* genesis_ptr;
  StateType* stream_candidate_ptr;
  auth::AuthorityPrefixCheckpoint<R> exec_authority_prefix;
  struct { uint32_t identity; } link;
  EventRing ring;
  uint8_t stream_root[32];
  uint32_t stream_root_known, error, request_count, pad;
};
using Validator = LiveActor<runtime::ROOTS, runtime::SESSIONS, TC_HISTORY, N>;
#elif defined(TC_TRAFFIC_ROOTS)
using Validator=Actor<runtime::ROOTS,runtime::SESSIONS,TC_HISTORY,16,N,65536>;  // traffic harness switch (genesis.cuh)
#else
using Validator=Actor<2,8,TC_HISTORY,16,N,65536>;
#endif
using XT=ExecTypes<Validator>;
static_assert(XT::H >= mb::RECORDS, "executor too small for source");
struct Row {
  uint64_t sequence, accepted_ns, copied_ns, start_ns, finish_ns, ordered, executed, applied, refused;
  uint8_t node[32], state_root[32], receipt_root[32], rolling_root[32], result_digest[32];
};
struct Local {
  mb::Queue* queue;
  uint64_t consumed, ready_observed_ns;
  uint32_t role, error, next, rows, job, good[2], bad, copied;
  TermAnchor applied;
  term_wire::ProofFrame<N> proof;
  TermVerifyBlock<N> verify;
  TermExecutionPath path;
  TermOrderSeal seals[mb::RANGES];
#if TC_CB_TERM_EAGER_EXEC
  TermAnchor preview_prior, preview_target;
  TermOrderSeal preview_seal;
  uint32_t drain_ready, proof_tail;
  bool private_mode;
  uint32_t private_rows, private_promoted;
  TermAnchor private_anchor, private_target;
  RowRing<TermOrderSeal> private_seals;
  RowRing<uint64_t> private_started, private_finished;
#if TC_BATCH_POOL
  coreb::ExecFinish private_finish_step;
#endif
  uint64_t tail_sequence, tail_ranges;
  uint64_t drain_launches, drain_turns, drain_followups;
  // Discard and continue: the range each private row executed, how many leading
  // ranges of the COMMIT being checked match the private rows (keep), and counts.
  RowRing<TermRange> private_ranges;
  uint32_t keep, discard_ready;
  uint64_t private_discards, private_discarded_rows, private_stale, private_depth_max;
#if TC_LIVE_SINK_SPEC_FAULT
  uint32_t faulted;
  TermRange fault_range;
  TermAnchor fault_target;
#endif
#endif
  RowRing<Row> results;
  RowRing<uint64_t> mailbox_observed;
};
__device__ Local local;
__device__ TermOrderSeal private_seal_span[mb::RANGES];  // ring builds: a run of private rows' seals that wraps
// The lowest row still held (ring builds: the rows below it were overwritten; 0 otherwise).
__device__ __forceinline__ uint32_t rows_held_from() {
#if TC_CB_TERM_RANGE_RING
  uint32_t top=local.rows;
#if TC_CB_TERM_EAGER_EXEC
  if (local.private_rows>top) top=local.private_rows;
#endif
  return top>RECORD_LIMIT ? top-RECORD_LIMIT : 0u;
#else
  return 0u;
#endif
}
__device__ Validator validator;
__device__ Committee<N> committee;
__device__ CryptoScratch crypto_work;
__device__ HotScratch hot;
__device__ HotGrant grant;
__device__ settle::Ring imports;
__device__ XT::Work workload;
__device__ XT::Scratch scratch;
#if TC_CB_TEST_STATE_BANK
// Banks 2.. of the state ring (core_b_exec.cuh live_bank); 0 and 1 are
// validator.stream_candidate and workload.candidate.
__device__ XT::State extra_banks[LIVE_STATE_BANKS > 2 ? LIVE_STATE_BANKS - 2 : 1];
#endif
__device__ uint8_t leaves[mb::RECORDS][32], nodes[mb::RECORDS][32];
__device__ bool verified_body_groups[mb::RANGES];
__device__ auth::Request frames[1][mb::RECORDS];
__device__ uint64_t frames_loaded_seq = UINT64_MAX;
__device__ uint32_t frames_loaded_j;
// Deliberately broken variants for the abort probe only (-DTC_LIVE_SINK_MUTANT=1,
// tc_live_sink_mutant); a normal build has none of them.
#if TC_LIVE_SINK_MUTANT
__device__ uint32_t mutant;
TC_FN bool mutated(uint32_t which) { return mutant == which; }
#else
TC_FN constexpr bool mutated(uint32_t) { return false; }
#endif
#if TC_LIVE_SINK_SPEC_FAULT
__device__ uint64_t spec_faults;  // private_prefix_sink.cuh spec_fault
#endif
// Result certificates (docs/state-commitments.md): every executed range's result goes on the
// result board, where this validator's ordering module (the key holder) signs it. This module stays keyless.
namespace rb=tc::consensus::coreb::result_board;
__device__ rb::Board* results_board;
// TEST ONLY (TC_TERM_TEST_RESULT_FAULT=role:range in the driver): from this row on, the board copy of the
// state root has its first byte flipped, so this validator signs a result the others did not compute.
__device__ uint32_t result_fault_from=UINT32_MAX;
__device__ uint64_t result_faulted;
