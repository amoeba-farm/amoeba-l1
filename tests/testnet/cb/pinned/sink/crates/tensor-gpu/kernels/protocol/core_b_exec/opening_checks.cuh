// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The receipt/rolling fusion helpers, and the refusal equivalence (TC_CB_REFUSAL_EQUIVALENCE):
// the opening's signatures, the nonce contenders, and the corrected nonce refusals.

#if TC_CB_LIVE_RECEIPT_ROLLING_FUSION && !(TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE))
TC_FN bool receipt_rolling_prefill(const ExecJob& x, parallel::GridGroup g, uint32_t first) {
  return tc_receipt_rolling_fusion == 2 && !exec_speculative(x) && !exec_promoted(x) &&
         x.in.count == PREFILL_ROWS && dense::mode && dense::denominator_mode == 2 && first == 0 &&
         gridDim.x == PREFILL_GRID && blockDim.x == PREFILL_BLOCK &&
         g.size() == PREFILL_GRID * PREFILL_BLOCK;
}

TC_FN uint32_t rolling_short_lane_count(const ExecJob& x, parallel::GridGroup g, uint32_t first, bool prepared) {
  if (!prepared || tc_receipt_rolling_fusion != 2 || exec_speculative(x) || exec_promoted(x) ||
      !dense::mode || dense::denominator_mode != 2 || first || x.in.count < 1024 || x.in.count > dense::N ||
      gridDim.x < 4 || blockDim.x % 32 || receipt_rolling_prefill(x, g, first)) return 0;
  const uint32_t auth_lanes = g.size() - 32;
  const uint32_t tail = x.in.count % auth_lanes;
  return tail ? auth_lanes - ((tail + 31) & ~31u) : 0;
}

TC_FN uint32_t rolling_short_prefix(uint32_t count, uint32_t short_lanes) {
  return min(count / 2, 5 * short_lanes);
}
#endif

#if TC_CB_REFUSAL_EQUIVALENCE
#if !TC_CB_SPARSE_RETRY_FACTS || !TC_CB_EXEC_OVERLAP_AUTH_ROOT || !TC_CB_MIXED_SPARSE_NONCE
#error TC_CB_REFUSAL_EQUIVALENCE requires normalized signature verdicts and sparse nonce admission
#endif
__device__ unsigned long long corrected_ranges, corrected_rows;
extern "C" __global__ void tc_live_refusal_equivalence_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) { out[0] = corrected_ranges; out[1] = corrected_rows; }
}

#if TC_CB_PREVERIFY_NONCE_CONTENDERS
#if TC_CB_ADAPTIVE_OPENING_VERIFY
#if TC_CB_REUSE_OPENING_VERDICTS
// The job owns both the immutable request span and the committed opening
// authority until execution finishes. Store the ordinal's normalized answer
// independently of the provisional dense point and frozen fact storage.
TC_FN bool reuse_opening_verdict(uint32_t i, parallel::VerificationFact& fact) {
  if (!retry_facts::ready || i >= dense::N) return false;
  const auto answer = retry_facts::answers[i];
  if (answer.opening_slot != fact.session) return false;
  fact.valid = answer.valid;
  fact.verified_opening_trade = 1;
  return true;
}

template<typename W>
__device__ void save_opening_verdicts(const W* work, parallel::GridGroup g) {
  if (!retry_facts::enabled || tc_cb_exec.in.count > dense::N) return;
  for (uint32_t i = g.rank(); i < tc_cb_exec.in.count; i += g.size()) {
    const auto& fact = work->facts[i];
    if (fact.verified_opening_trade)
      retry_facts::answers[i] = {fact.session, fact.valid != 0};
  }
  if (!g.rank()) retry_facts::ready = true;
  g.sync();
}
#endif
// Resolve existing-session signatures on the full grid before nonce admission.
template<typename State, typename W, typename Sc>
__device__ __noinline__ void verify_opening_signatures(const State& opening, W* work, Sc*, parallel::GridGroup g) {
  const auto& job = tc_cb_exec;
  const bool grouped = dense::mode && job.in.count <= dense::N;
#if TC_CB_SPARSE_NORMALIZATION
  const unsigned residual_groups = grouped && dense::denominator_mode == 2 ?
      dense::product_group_count<4>(job.in.count) : 0;
  for (unsigned i = g.rank(); i < residual_groups / 32; i += g.size()) dense::residual_map[i] = 0;
  if (!g.rank()) dense::residual_points = 0;
#endif
#if TC_CB_LAZY_KEY_TABLES && TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
  // Group unverified opening-session trades by session slot so adjacent threads
  // in a warp share the same 30 KB KeyTable<2> in L1/L2 cache (eliminating
  // random-DRAM L2 thrashing on followers across thousands of active keys).
  if (!g.rank()) work->admit.query_count = 0;
  g.sync();
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    if (grouped) dense::active[i] = 0;
    auto& f = work->facts[i];
    if (f.profile != 2 || f.session >= opening.session_count) continue;
#if TC_CB_TERM_ACK_LOOKAHEAD || TC_CB_INGRESS_AUTH
    if (f.verified_opening_trade) continue;
#endif
    const auto& e = job.in.events[i];
    if (!parallel::wadmit::fact_matches(f, false, opening.sessions[f.session].key, e)) continue;
#if TC_CB_REUSE_OPENING_VERDICTS
    if (reuse_opening_verdict(i, f)) continue;
#endif
    const uint32_t pos = atomicAdd(&work->admit.query_count, 1u);
    work->admit.nonce_order[pos] = (uint64_t(f.session) << 32) | i;
  }
  g.sync();
  const uint32_t todo = work->admit.query_count;
  if (todo > 256 && todo <= 8192) {
    uint32_t width = 1;
    while (width < todo) width <<= 1;
    for (uint32_t i = todo + g.rank(); i < width; i += g.size()) work->admit.nonce_order[i] = UINT64_MAX;
    g.sync();
    const uint32_t rank = g.rank(), lanes = g.size();
    for (uint32_t span = 2; span <= width; span <<= 1) {
      for (uint32_t stride = span >> 1; stride; stride >>= 1) {
        for (uint32_t pair = rank; pair < width / 2; pair += lanes) {
          const uint32_t left = (pair / stride) * (2 * stride) + pair % stride, right = left + stride;
          const uint64_t x = work->admit.nonce_order[left], y = work->admit.nonce_order[right];
          if ((x > y) == ((left & span) == 0)) {
            work->admit.nonce_order[left] = y;
            work->admit.nonce_order[right] = x;
          }
        }
        g.sync();
      }
    }
  }
  for (uint32_t k = g.rank(); k < todo; k += g.size()) {
    const uint32_t i = uint32_t(work->admit.nonce_order[k]);
    auto& f = work->facts[i];
    f.valid = exec_verify_session_fact(opening, f, work->scratch[i], job.identity,
                                       job.in.events.start + i, grouped ? i : dense::N);
    f.verified_opening_trade = 1;
  }
#else
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    if (grouped) dense::active[i] = 0;
    auto& f = work->facts[i];
    if (f.profile != 2 || f.session >= opening.session_count) continue;
#if TC_CB_TERM_ACK_LOOKAHEAD || TC_CB_INGRESS_AUTH
    if (f.verified_opening_trade) continue;
#endif
    const auto& e = job.in.events[i];
    if (!parallel::wadmit::fact_matches(f, false, opening.sessions[f.session].key, e)) continue;
#if TC_CB_REUSE_OPENING_VERDICTS
    if (reuse_opening_verdict(i, f)) continue;
#endif
    f.valid = exec_verify_session_fact(opening, f, work->scratch[i], job.identity,
                                       job.in.events.start + i, grouped ? i : dense::N);
    f.verified_opening_trade = 1;
  }
#endif
  g.sync();
  if (grouped) {
    dense::finish(g.rank(), g.size(), 0, job.in.count, nullptr, work->facts);
#if TC_CB_SPARSE_NORMALIZATION
    if (!g.rank()) dense::residual_groups = residual_groups;
#endif
    g.sync();
  }
#if TC_CB_REUSE_OPENING_VERDICTS
  save_opening_verdicts(work, g);
#endif
}

__device__ uint32_t precheck_next_range;

#if TC_CB_VERIFY_FIRST_ON_REPLAY
#if TC_CB_CHECK_BEFORE_MATCH
constexpr uint32_t verify_first_on_replay = 5;
#else
__device__ uint32_t verify_first_on_replay;
#endif
__device__ unsigned long long verify_first_jobs, verify_first_rows;
constexpr uint32_t FORCE_VERIFY_FIRST = 5, FORCE_OPTIMISTIC = 6, READ_ORDER_STATS = 7;
constexpr uint32_t CURRENT_NEGATIVE_HINT = 8, READ_CURRENT_HINT = 9;
__device__ unsigned long long early_hint_jobs, early_hint_facts;
struct VerificationOrderStats {
  uint64_t first_jobs, first_rows, optimistic_walks, optimistic_rows, fallback_jobs, fallback_rows, retries, promotions;
};
__device__ VerificationOrderStats verification_order_stats[2]; // canonical, private preview

TC_FN bool controlled_verification_order() {
  return verify_first_on_replay == FORCE_VERIFY_FIRST || verify_first_on_replay == FORCE_OPTIMISTIC;
}
__device__ uint64_t replay_cost_ns, verification_credit_ns;
// Credit an expensive speculative failure once per consecutive observed range.
// Re-executing the same private/public range cannot manufacture a second observation.
struct RangeEvidence {
  uint64_t begin = 0, end = 0;
  bool expensive = false;

  TC_FN bool advance(uint64_t first, uint64_t last, bool incident, bool current_hint) {
    if (first == begin && last == end) return current_hint;
    const bool next_hint = last > first && end == first && expensive && incident;
    begin = first; end = last; expensive = incident;
    return next_hint;
  }
};
__device__ RangeEvidence replay_evidence;

extern "C" __global__ void tc_live_verify_first_on_replay(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
#if !TC_CB_CHECK_BEFORE_MATCH
  if (mode <= 3 || mode == FORCE_VERIFY_FIRST || mode == FORCE_OPTIMISTIC || mode == CURRENT_NEGATIVE_HINT) verify_first_on_replay = mode;
#endif
  if (mode == READ_CURRENT_HINT) {
    out[0] = early_hint_jobs; out[1] = early_hint_facts;
    return;
  }
  if (mode == READ_ORDER_STATS) {
    for (uint32_t i = 0; i < 2; ++i) {
      const auto& s = verification_order_stats[i];
      auto* row = out + 8 * i;
      row[0] = s.first_jobs; row[1] = s.first_rows;
      row[2] = s.optimistic_walks; row[3] = s.optimistic_rows;
      row[4] = s.fallback_jobs; row[5] = s.fallback_rows;
      row[6] = s.retries; row[7] = s.promotions;
    }
    return;
  }
  out[0] = verify_first_on_replay;
  out[1] = verify_first_jobs;
  out[2] = verify_first_rows;
}
#endif
#endif
// A second request with the same unused nonce may displace the first one.
// Discover candidate pairs as a scheduling hint. Each selected request still
// verifies independently against the exact open-session key and signed bytes.
template<typename State, typename W, typename Sc>
__device__ __noinline__ void verify_nonce_contenders(const State& opening, W* work, Sc* s, parallel::GridGroup g) {
  const auto& job = tc_cb_exec;
  constexpr uint32_t slots = sizeof(s->contender_owner) / sizeof(uint32_t);
  static_assert((slots & (slots - 1)) == 0);
  for (uint32_t i = g.rank(); i < slots; i += g.size()) s->contender_owner[i] = UINT32_MAX;
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) s->contender[i] = 0;
  g.sync();
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    const auto& f = work->facts[i];
    if (f.profile != 2 || f.session >= opening.session_count) continue;
    const auto& session = opening.sessions[f.session];
    const uint64_t nonce = auth::read64(job.in.events[i].bytes + 80);
    if (auth::window_state(session.nonce, nonce) != auth::NONCE_FREE) continue;
    uint32_t slot = parallel::wadmit::ring_hash(session.account, 0, session.id, nonce) & (slots - 1);
    // A collision or a full probe chain can only forgo early verification.
    for (uint32_t probe = 0; probe < 4; ++probe, slot = (slot + 1) & (slots - 1)) {
      const uint32_t other = atomicCAS(&s->contender_owner[slot], UINT32_MAX, i);
      if (other == UINT32_MAX) break;
      if (work->facts[other].session == f.session && auth::read64(job.in.events[other].bytes + 80) == nonce) {
        atomicExch(&s->contender[i], 1u);
        atomicExch(&s->contender[other], 1u);
        break;
      }
    }
  }
  g.sync();
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    if (!s->contender[i]) continue;
    auto& f = work->facts[i];
#if TC_CB_TERM_ACK_LOOKAHEAD
    if (f.verified_opening_trade) continue;
#endif
    const auto& event = job.in.events[i];
    const auto& session = opening.sessions[f.session];
    if (parallel::wadmit::fact_matches(f, false, session.key, event)) {
#if TC_CB_REUSE_OPENING_VERDICTS
      if (reuse_opening_verdict(i, f)) continue;
#endif
      f.valid = exec_verify_session_fact(opening, f, work->scratch[i], job.identity, job.in.events.start + i);
#if TC_CB_ADAPTIVE_OPENING_VERIFY
      f.verified_opening_trade = 1;
#endif
#if TC_CB_REUSE_OPENING_VERDICTS
      if (retry_facts::enabled && job.in.count <= dense::N)
        retry_facts::answers[i] = {f.session, f.valid != 0};
#endif
    }
  }
  g.sync();
#if TC_CB_REUSE_OPENING_VERDICTS
  if (!g.rank() && retry_facts::enabled && job.in.count <= dense::N)
    retry_facts::ready = true;
  g.sync();
#endif
}

#endif

// Only fully normalized negative verdicts enter here. For a nonce refusal the
// hypothetical valid trade already made no change to the book, balances,
// receipts or nonce window. The exact refusal still changes the transcript.
template<typename A, typename W, typename Sc>
__device__ __noinline__ void correct_nonce_refusals(A& a, W* w, Sc* s, parallel::GridGroup g) {
  const auto& opening = live_committed(a);
  const auto& job = tc_cb_exec;
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    const auto& fact = w->facts[i];
    if (!dense::active[i] || fact.valid) continue;
    const auto code = w->admissions[i];
    const auto& event = job.in.events[i];
    auth::Parsed parsed{};
    if ((code != auth::RETRY && code != auth::NONCE_CONFLICT && code != auth::NONCE_EXPIRED &&
         code != auth::ALREADY_EXECUTED
#if TC_CB_PREVERIFY_NONCE_CONTENDERS
         && code != auth::BAD_SIGNATURE
#endif
         ) || fact.session >= opening.session_count ||
        !auth::parse(event.bytes, event.length, parsed) || parsed.kind != auth::TRADE) {
      atomicOr(&s->auth_fallback, 1u);
      continue;
    }
    const auto& session = opening.sessions[fact.session];
    if (session.account != parsed.account || session.id != parsed.session ||
        !parallel::wadmit::fact_matches(fact, false, session.key, event)) {
      atomicOr(&s->auth_fallback, 1u);
      continue;
    }
    atomicAdd(&s->corrected_refusals, 1u);
  }
  g.sync();
  // A single would-have-applied request can shift every later position.
  // Reexecute from the opening state if any verdict cannot be corrected.
  if (!g.rank() && !s->corrected_refusals) s->auth_fallback = 1;
  g.sync();
  if (s->auth_fallback) return;
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    if (!dense::active[i] || w->facts[i].valid) continue;
    w->admissions[i] = auth::BAD_SIGNATURE;
    w->results[i] = {};
  }
  if (!g.rank()) { ++corrected_ranges; corrected_rows += s->corrected_refusals; }
  g.sync();
}
#endif

