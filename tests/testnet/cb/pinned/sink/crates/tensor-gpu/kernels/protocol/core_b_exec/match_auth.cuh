// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// Matching and authentication side by side (TC_CB_EXEC_OVERLAP_AUTH_MATCH), the bound-session row check,
// and the parallel signature families (TC_CB_PARALLEL_SIGNATURE_FAMILIES).

#if TC_CB_EXEC_OVERLAP_AUTH_MATCH
// Only the provisional existing-session trade walk enables this work. Each
// verifier reads the opening sessions and private input facts. Block zero's
// ordered walk changes the candidate market and its own matching buffers.
template<typename State, typename W, typename Sc, bool DeferredGrant> struct MatchAuthentication {
  const State& parent;
  State* authority_state;
  W* work;
  Sc* scratch;
  typename Sc::AuthorityCheckpoint& authority_prefix;
  uint32_t count;
  uint64_t executed;
  bool keep_root_wave;
#if TC_CB_FOREGROUND_PROJECTION
  __device__ void foreground_done() const {
    if (!count) ack_lookahead::foreground_done(ack_lookahead::MARKET);
  }
#endif

  __device__ void operator()(uint32_t rank, uint32_t lanes) const {
#if TC_CB_TEST_AUTH_ROOT
    if (tc_auth_root_test_mode == 2) return;
#endif
    const auto& job = tc_cb_exec;
    // Primed jobs keep the short root wave for their receipt pipeline.
    // Otherwise use the whole ordered walk to schedule exact key work.
    const uint32_t root_lanes = keep_root_wave ? lanes + blockDim.x - 32 : 0;
    const uint32_t n = count > root_lanes ? count - root_lanes : 0;
#if TC_AUTH_MERKLE_AUTHORITY
    constexpr bool fold = false;
#else
    const bool fold = authority_state && lanes >= 2 * blockDim.x && !(blockDim.x % 32) &&
        sha_domain_blocks(2 + decltype(scratch->authority)::ROOT_WORDS +
                          authority_state->session_count * auth::AUTHORITY_SESSION_WORDS) >= 4 * blockDim.x;
    if (fold && rank < blockDim.x) {
      // Keep the compression chain on its own CTA. The remaining CTAs
      // cover every signature ordinal using the smaller stride.
      prepare_authority_digest<false,true>(*authority_state, nullptr, scratch->authority, authority_prefix,
                                           executed, parallel::BlockGroup{});
      return;
    }
#endif
#if TC_AUTH_MERKLE_AUTHORITY
    // An empty queue was sealed by admission. Its immutable length also lets
    // late CTAs avoid racing the last writer of sealed.
    if (authority_state && scratch->authority.dirty_exact && scratch->authority.subgrid_total &&
        blockDim.x >= 64 && !(blockDim.x % 32)) {
      __shared__ unsigned claim;
      finish_idle_authority(*authority_state, scratch->authority, claim);
    }
#endif
#if TC_CB_ROLLING_FRAME_PREHASH
    if (authority_state && !keep_root_wave && (!count || count == job.in.count) &&
        job.in.count >= 1024 && !exec_speculative(job)) {
      const unsigned first = fold ? rank - blockDim.x : rank;
      const unsigned stride = fold ? lanes - blockDim.x : lanes;
      for (unsigned i = first; i < job.in.count; i += stride)
        rolling_frame_digest(job.in.events[i], scratch->rolling_frames[i], true);
      // Both idle callers join the grid before any consumer reads this flag.
      if (!first) scratch->rolling_frames_ready = 1;
    }
#endif
    if (!count) {
#if TC_CB_TERM_ACK_LOOKAHEAD
      if (ack_lookahead::placement == ack_lookahead::MARKET_FIRST &&
          ack_lookahead::next && ack_lookahead::projected == ack_lookahead::NONE) {
        if (fold) { rank -= blockDim.x; lanes -= blockDim.x; }
        ack_lookahead::project(parent, scratch->session_index, work->scratch, rank, lanes, ack_lookahead::MARKET);
        if (!rank) ack_lookahead::market_complete = true;
      }
#endif
      return;
    }
    if (fold) { rank -= blockDim.x; lanes -= blockDim.x; }
#if TC_CB_DEFER_GRANT_PROOF
    const uint32_t preparation_lanes = DeferredGrant ? scratch->grant_index.table_count * 64 : 0;
    if (preparation_lanes && preparation_lanes < lanes) {
      if (rank < preparation_lanes) {
        exec_deferred_grant_proof(work, scratch->grant_index, rank / 32);
        return;
      }
      rank -= preparation_lanes;
      lanes -= preparation_lanes;
    }
#endif
    const bool grouped = dense::mode && count <= dense::N;
    for (uint32_t i = rank; i < n; i += lanes) {
      const auto& fact = work->facts[i];
#if TC_CB_DEFER_GRANT_PROOF
      if (DeferredGrant && fact.profile == 2 && fact.session >= parent.session_count) continue;
#endif
      if (grouped) dense::active[i] = 0;
      if (fact.profile != 2) continue;
#if TC_CB_ADAPTIVE_OPENING_VERIFY
      if (fact.verified_opening_trade && fact.session < parent.session_count &&
          parallel::wadmit::fact_matches(fact, false, parent.sessions[fact.session].key, job.in.events[i])) continue;
#endif
      if (!exec_verify_session_fact(parent, fact, work->scratch[i], job.identity,
                                    job.in.events.start + i, grouped ? i : dense::N))
        atomicOr(&scratch->auth_fallback, 1u);
    }
#if TC_CB_DEFER_GRANT_PROOF
    if (DeferredGrant && authority_state) {
      for (uint32_t j = rank; j < scratch->deferred_trade_count; j += lanes) {
        const uint32_t i = scratch->deferred_trade[j];
        const auto* table = pending_trade_table(work, scratch->grant_index, i,
                                                parent.session_count, authority_state->session_count);
        if (!table) continue;
        if (grouped) dense::active[i] = 0;
        auto& fact = work->facts[i];
        fact.grant_table = table;
        if (!exec_verify_session_fact(parent, fact, work->scratch[i], job.identity,
                                      job.in.events.start + i, grouped ? i : dense::N))
          atomicOr(&scratch->auth_fallback, 1u);
        scratch->deferred_trade[j] = i | Sc::DEFERRED_CHECKED;
      }
    }
#endif

    if (!rank) scratch->auth_checked_prefix = n;
  }
};
#endif
template<uint32_t H>
TC_FN void exec_queue_falcon(parallel::VerificationFact& f, auth::Scratch& row, uint32_t i,
                             parallel::FalconQueue<H>& queue, bool already_parsed = false) {
  if (f.profile != 1 && f.profile != parallel::FALCON_SESSION_PROFILE) return;
  const auto start = parallel::start_falcon(f.falcon_key(), f.wire(), row, exec_memo_may_hit, already_parsed);
  if (start == parallel::FalconStart::decoded) {
    queue.append(i);
  } else {
    f.valid = start == parallel::FalconStart::remembered;
    if (f.profile == parallel::FALCON_SESSION_PROFILE) f.session_pad |= parallel::FALCON_VERIFIED;
#if TC_CB_EXEC_DIAG
    const unsigned mask = __activemask();
    const unsigned hits = __ballot_sync(mask, f.valid);
    if ((threadIdx.x & 31) == unsigned(__ffs(mask) - 1)) {
      if (hits) CBX_N(0, __popc(hits));
      if (mask != hits) CBX_N(2, __popc(mask ^ hits));
    }
#endif
  }
}
TC_FN void exec_finish_falcon(parallel::VerificationFact& f, auth::Scratch& row) {
  const bool valid = parallel::finish_falcon(f.falcon_key(), row, exec_memo_may_hit);
  if (!(threadIdx.x & 31)) {
    f.valid = valid;
    if (f.profile == parallel::FALCON_SESSION_PROFILE) f.session_pad |= parallel::FALCON_VERIFIED;
    CBX_N(2, 1);
  }
}

template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void verify_bound_session_row(const auth::State<R,S,H>& parent, const auth::Request* ev,
    uint32_t n, parallel::VerificationFact& f, auth::Scratch& row_scratch, uint32_t v,
    uint64_t start, const uint32_t* map, uint32_t i, bool grouped) {
#if TC_CB_SPARSE_RETRY_FACTS
    if (retry_facts::ready && !map && f.session < parent.session_count &&
#if TC_CB_REUSE_OPENING_VERDICTS
        n <= dense::N && ev == static_cast<const auth::Request*>(tc_cb_exec.in.events)
#else
        grouped
#endif
        ) {
      const auto answer = retry_facts::answers[i];
      // prepare_fact just rebound this row from the unchanged parent. Only a
      // verified opening key is reusable; grants and replacement keys reverify.
      if (answer.opening_slot == f.session && equal(f.key, parent.sessions[f.session].key, 32)) {
        f.valid = answer.valid;
        const unsigned lanes = __activemask();
        const unsigned valid = __ballot_sync(lanes, answer.valid);
        if (threadIdx.x % 32 == __ffs(lanes) - 1) {
          atomicAdd(&retry_facts::positive, static_cast<unsigned long long>(__popc(valid)));
          if (lanes != valid)
            atomicAdd(&retry_facts::negative, static_cast<unsigned long long>(__popc(lanes ^ valid)));
        }
        return;
      }
    }
#endif
    f.valid = exec_verify_session_fact(parent, f, row_scratch, v, start + (map ? map[i] : i), grouped ? i : dense::N);
}

#if TC_CB_PARALLEL_SIGNATURE_FAMILIES
namespace signature_families {
__device__ uint32_t root_warps;
__device__ unsigned long long waves, root_checks;
constexpr uint32_t BY_WORK = UINT32_MAX - 1;
__device__ uint32_t next_ticket;

extern "C" __global__ void tc_live_signature_family_warps(uint32_t value, unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (value != UINT32_MAX && !tc_cb_replay) root_warps = value;
  out[0] = root_warps; out[1] = waves; out[2] = root_checks;
}

} // namespace signature_families

template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ void exec_mixed_signature_facts(const auth::State<R,S,H>& parent,
    const auth::Request* ev, uint32_t n, parallel::VerificationFact* facts, auth::Scratch* scratch,
    uint32_t v, uint64_t start, const uint32_t* map, const parallel::FalconQueue<H>& queue,
    parallel::GridGroup g, uint32_t requested_warps, bool grouped) {
  const uint32_t warp = (threadIdx.x / 32) * gridDim.x + blockIdx.x;
  const uint32_t root_warps = min(queue.count, requested_warps);
  if (warp < root_warps) {
    for (uint32_t j = warp; j < queue.count; j += root_warps) {
      const auto i = queue.rows[j];
      exec_finish_falcon(facts[i], scratch[i]);
    }
  } else {
    const uint32_t width = g.size() - root_warps * 32;
    for (uint32_t i = (warp - root_warps) * 32 + threadIdx.x % 32; i < n; i += width)
      if (facts[i].profile == 2) verify_bound_session_row(parent, ev, n, facts[i], scratch[i], v, start, map, i, grouped);
  }
  if (!g.rank()) { ++signature_families::waves; signature_families::root_checks += queue.root_count; }
  g.sync();
}
// Schedule one Falcon proof or one warp of independent session checks per
// ticket. Tickets cover actual arrived rows. Their execution order cannot
// affect admission because every worker writes back to its input ordinal.
template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ void exec_signature_tickets(const auth::State<R,S,H>& parent,
    const auth::Request* ev, uint32_t n, parallel::VerificationFact* facts, auth::Scratch* scratch,
    uint32_t v, uint64_t start, const uint32_t* map, const parallel::FalconQueue<H>& queue,
    parallel::GridGroup g, bool grouped) {
  using namespace signature_families;
  const uint32_t rank = g.rank(), lane = threadIdx.x % 32;
  const uint32_t controls = queue.count, tiles = (n + 31) / 32, total = controls + tiles;
  for (;;) {
    uint32_t ticket = 0;
    if (!lane) ticket = atomicAdd(&next_ticket, 1u);
    ticket = __shfl_sync(0xffffffffu, ticket, 0);
    if (ticket >= total) break;
    // Spread the two families through the shared work list. A warp finishing
    // a cheap tile is free to claim the next proof, regardless of its type.
    const uint32_t earlier = ticket * controls / total;
    if ((ticket + 1) * controls / total != earlier) {
      const uint32_t i = queue.rows[earlier];
      exec_finish_falcon(facts[i], scratch[i]);
    } else {
      const uint32_t i = (ticket - earlier) * 32 + lane;
      if (i < n && facts[i].profile == 2)
        verify_bound_session_row(parent, ev, n, facts[i], scratch[i], v, start, map, i, grouped);
    }
    __syncwarp();
  }
  if (!rank) { ++waves; root_checks += queue.root_count; }
  g.sync();
}
#endif

