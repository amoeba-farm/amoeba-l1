// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: accept_commit, speculate, the follower execution modes, execute_commit and the kernels that
// launch them (tc_live_sink_accept, _speculate, _execute, _commit_turn).

static __device__ __noinline__ void accept_commit(parallel::GridGroup g) {
  if (!local.queue || local.error || blockDim.x<TermVerifyBlock<N>::threads || blockDim.x%32 || blockDim.y!=1 || blockDim.z!=1 || gridDim.x<2) return;
  auto& item=local.queue->items[local.consumed%mb::SLOTS];
#if TC_CB_100K_SCALE
  // Route before checking the prior anchor, market domain and order seals.
  // Rank zero samples publication once with an L2-coherent acquire so every worker joins the same grid work.
  if (!g.rank()) {
    local.job=atomicAdd(&item.phase,0u)==mb::READY;
    if (local.job) {
      __threadfence();
      const uint32_t s=atomicAdd(&item.market_slot,0u), mid=atomicAdd(&item.market_id,0u);
      page_work.ok=(s<MAX_MARKETS && mid==market_slots[s].market_id) ? s : NIL;
    }
  }
  g.sync();
  if (!local.job) return;
  const uint32_t target_slot=page_work.ok;
  if (target_slot==NIL || !switch_market_slot(target_slot,g)) {
    if (!g.rank()) fail(item,1);
    g.sync();
    return;
  }
#endif
  if (!g.rank()) {
    local.job=0; local.bad=0; local.good[0]=local.good[1]=0;
    if (atomicAdd(&item.phase,0u)==mb::READY) {
      __threadfence();
      local.ready_observed_ns=now_ns();
      if (!next_item(item,mb::READY) || !item.range_count || item.range_count>mb::RANGES ||
          item.wire_size>sizeof(item.proof) || !term_same_anchor(item.prior,local.applied) ||
          !term_wire::read_proof(item.proof,item.wire_size,committee.genesis,MARKET,local.proof.header,local.proof.certificate) ||
          local.proof.header.phase!=TERM_COMMIT || !term_same_anchor(local.proof.header.target,item.target)) fail(item,1);
      else local.job=1;
    }
  }
  g.sync(); if (!local.job) return;
  uint32_t first=0;
#if TC_CB_TERM_EAGER_EXEC
  if (local.private_mode) {
    // Reuse only the leading private rows that executed exactly this COMMIT's
    // ranges; every later range is materialized from the COMMIT's own bodies.
    if (!g.rank()) {
      const uint32_t avail = min(item.range_count, local.private_rows - local.rows);
      uint32_t keep = 0;
      while (keep < avail && same_range(item.ranges[keep], local.private_ranges[local.rows + keep]) &&
             item.body[keep].count == local.private_seals[local.rows + keep].orders) ++keep;
      local.keep = keep;
    }
    g.sync();
    first = local.keep;
    for (uint32_t j = g.rank(); j < first; j += g.size())
      local.seals[j] = local.private_seals[local.rows + j];
    g.sync();
  } else if (item.range_count == 1 && frames_loaded_seq == UINT64_MAX && term_same_anchor(item.prior, local.preview_prior) && item.ranges[0].term == local.preview_target.term &&
      item.ranges[0].end == local.preview_target.position && local.preview_seal.orders == item.body[0].count &&
      equal(item.ranges[0].orders, local.preview_seal.root, 32)) {
    if (!g.rank()) local.seals[0] = local.preview_seal;
    g.sync();
    first=1;
  }
#endif
  // Only the last range shares its copy/seal with certificate verification.
  // Each earlier range leaves its verified seal in local.seals[j].
  const bool overlap_proof = parallel_bodies::enabled == 2;
  const uint32_t last = item.range_count - 1;
  const bool parallel_last = overlap_proof || (parallel_bodies::enabled && item.range_count-first > 1);
  // Even a completely reused private prefix needs the overlapped proof check.
  if (first == item.range_count && overlap_proof) {
    if (!parallel_bodies::materialize(item, first, g) && !g.rank()) local.bad = 1;
    g.sync();
  }
  for (uint32_t j = first; j < item.range_count; ++j) {
    const bool ok = j == last && parallel_last ? parallel_bodies::materialize(item, j, g)
                                               : materialize(item.body[j], item.ranges[j], j, g);
    if (!ok) {
      if (!g.rank()) local.bad = 1;
      g.sync();
      break;
    }
#if TC_CB_TERM_EXTERNAL_API
    if (item.range_count > 1 && !local.role) {
      const uint32_t count = item.body[j].count;
      for (uint32_t i = g.rank()*api::BODY_REPLY_ROWS; i < count; i += g.size()*api::BODY_REPLY_ROWS)
        reply_group(j, count, i, checked_groups[j][i / api::BODY_REPLY_ROWS]);
      g.sync();  // finish reading this tree before staging its successor
    }
#endif
  }
  if (!local.bad) {
    if (!blockIdx.x && !overlap_proof) {
      const bool valid=term_verify_prefix_block<N,true>(committee,MARKET,TERM_COMMIT,item.target,local.proof.certificate,local.verify);
      if (!threadIdx.x) local.good[0]=valid || mutated(4);
    } else if (blockIdx.x==1 && threadIdx.x<32) {
      const bool valid=term_execution_path(committee.genesis,MARKET,local.applied,item.target,item.ranges,
                                           local.seals,item.range_count,local.path);
      if (!threadIdx.x) local.good[1]=valid;
    }
  }
  g.sync();
  if (!g.rank()) {
    if (local.bad || !local.good[0] || !local.good[1]) { fail(item,2); return; }
#if TC_CB_TERM_EAGER_EXEC
    if (local.private_mode) {
      // Only now, with the COMMIT's signatures and its path over its own bodies
      // checked: a private row it orders differently loses, with every row after it.
      if (first < min(item.range_count, local.private_rows - local.rows) &&
          !discard_private(local.rows + first)) { fail(item, 2); return; }
      for (uint32_t j = 0; j < first; ++j) {
        const auto& row = local.results[local.rows + j];
        const auto& target = local.path.anchors[j + 1];
        if (!private_anchor_matches(row, target, item.body[j].count)) { fail(item, 26); return; }
      }
    }
#endif
    // A prefix executed privately needs no frames. A matching speculative
    // singleton already owns its validated frames. All other writes ended at last.
    bool staged = true;
#if TC_CB_TERM_EAGER_EXEC
    staged = first < item.range_count || !local.private_mode;
#endif
    frames_loaded_seq = staged ? item.sequence : UINT64_MAX;
    frames_loaded_j = last;
    local.next=0; item.copied_ns=now_ns(); __threadfence();
    if (item.range_count == 1 && staged) atomicExch(&item.copied,1u);
    atomicExch(&item.phase,mb::CHECKED);
  }
}

extern "C" __global__ void tc_live_sink_accept() {
  accept_commit(parallel::GridGroup{nullptr});
}

#if TC_CB_TERM_EAGER_EXEC
static __device__ __noinline__ void speculate(parallel::GridGroup g, bool lookahead) {
#if TC_CB_CHECK_BEFORE_MATCH && !TC_WORM_PROPOSED
  // The drain can prepare signatures for later bodies. Market work waits for
  // the committed prefix, including when the worker has spare capacity.
  return;
#endif
  if (!local.queue || local.error || !local.rows) return;
  auto& p = local.queue->preview;
  auto& lane = tc_cb[local.role];
  auto& x = tc_cb_exec;
  if (!g.rank()) {
    const uint32_t want = local.rows + 1;
    if (lookahead) atomicMax(&p.requested, want);
    else atomicExch(&p.requested, want);
    local.job = 0;
    if (atomicAdd(&p.phase, 0u) == mb::PREVIEW_READY) {
      __threadfence();
      const uint32_t committed_phase = atomicAdd(&local.queue->items[local.consumed % mb::SLOTS].phase, 0u);
      const bool commit_waiting = committed_phase == mb::READY || committed_phase == mb::CHECKED;
      if (p.ordinal < want || (commit_waiting && (!lookahead || p.ordinal == want))) {
        atomicExch(&p.phase, mb::PREVIEW_COPIED);
      } else if (committed_phase != mb::CHECKED && p.ordinal == want && term_same_anchor(p.prior, local.applied) && x.state == X_FREE &&
                 lane.executed_position == local.applied.position && !lane.q_live && !lane.exec_busy) {
        TermAnchor target{};
        if (term_range_anchor(committee.genesis, MARKET, p.prior, p.range, target) &&
            term_same_anchor(target, p.target)) { local.bad = 0; local.job = 1; }
        else atomicExch(&p.phase, mb::PREVIEW_COPIED);
      }
    }
  }
  g.sync(); if (!local.job) return;
  if (!g.rank()) { frames_loaded_seq = UINT64_MAX; local.preview_seal.orders = 0; }
  const bool copied = materialize(p.body, p.range, 0, g);
  if (!g.rank()) {
    local.job = 0;
    if (copied && equal(local.seals[0].root, p.range.orders, 32)) {
      local.preview_prior = p.prior; local.preview_target = p.target; local.preview_seal = local.seals[0];
      const auto* parent = result_newest(lane);
      if (parent && parent->position == p.prior.position && equal(parent->node, p.prior.id, 32) &&
          batch::tc_batch.phase == batch::EMPTY) {
        auto& ring = validator.ring;
        ring.head=p.range.end; ring.floor=p.range.begin; ring.size=p.body.count; ring.slots=frames[0];
        x.owner=&validator; x.identity=local.role; x.in={}; x.out={}; ++x.generation;
        x.in.events.at=frames[0]; x.in.events.ring=&ring; x.in.events.start=p.range.begin;
        x.in.events.count=p.body.count; x.in.count=p.body.count;
        x.in.node.position=p.target.position; x.in.node.view=p.target.term; x.in.node.market=MARKET;
        copy32(x.in.node.id,p.target.id); copy32(x.in.node.parent,p.prior.id);
        x.speculative_parent={lane.spec_revision,parent->position,parent->executed,{},{}};
        copy32(x.speculative_parent.result,parent->digest);
        copy32(x.speculative_parent.version,live_committed(validator).market.digest);
        tc_cb_speculative.owner=nullptr;
        x.speculative=1; x.promoted=0; x.state=X_QUEUED;
        lane.spec_span=x.in.events; lane.spec_pinned=lane.exec_busy=1; ++lane.spec_started;
        batch::tc_batch.kind=batch::Kind(EXEC_KIND); batch::tc_batch.owner=&validator;
        batch::tc_batch.phase=batch::QUEUED;
        local.job=1;
        // The source can pin the successor while this range runs privately.
        // Its frames stay in the source module until its own parent is applied.
        if (lookahead) atomicMax(&p.requested, p.ordinal + 1);
      }
    }
    __threadfence(); atomicExch(&p.phase, mb::PREVIEW_COPIED);
  }
  g.sync(); if (!local.job) return;
  run_exec<Validator>(g); g.sync();
  if (!g.rank()) exec_finish(validator);
}

extern "C" __global__ void tc_live_sink_speculate() {
  speculate(parallel::GridGroup{nullptr}, false);
}

extern "C" __global__ void tc_live_sink_preview_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x || !local.queue) return;
  const auto& lane=tc_cb[local.role];
  out[0]=lane.spec_started; out[1]=lane.spec_saved; out[2]=lane.spec_promoted;
#if TC_LIVE_SINK_SPEC_FAULT
  // Fault-injection builds only: the leader's private mode never uses these lane
  // counters, so its record (live_cbx.preview) carries the injected losses, the
  // discards and the discarded rows instead.
  if (local.private_mode) { out[0]=spec_faults; out[1]=local.private_discards; out[2]=local.private_discarded_rows; }
#endif
}
#endif

TC_FN bool output_room() {
#if TC_CB_TERM_LIVE_RECEIPTS
  if (receipts && receipts->produced - atomicAdd(&receipts->released, 0u) >= rw::SEND_SLOTS) return false;
#endif
#if TC_CB_TERM_EXTERNAL_API
  if (api_results && api_results->produced - atomicAdd(&api_results->released, 0u) >= api::OUTBOX_SLOTS) return false;
#endif
  return true;
}

// Both optimizations act only on the canonical follower after the ordinary
// COMMIT, path and body checks. Mode and times are diagnostic module state.
#ifndef TC_FOLLOWER_EXEC_DEFAULT
#define TC_FOLLOWER_EXEC_DEFAULT 0
#endif
constexpr uint32_t FOLLOWER_GRID_FINISH = 1u, FOLLOWER_DEFER_GRANTS = 2u;
static_assert(TC_FOLLOWER_EXEC_DEFAULT >= 0 && TC_FOLLOWER_EXEC_DEFAULT <= 3);
__device__ uint32_t follower_exec_mode = TC_FOLLOWER_EXEC_DEFAULT;
__device__ bool leader_fallback_profile;
__device__ uint64_t follower_jobs, follower_run_ns, follower_copy_ns, follower_finish_ns;
#if TC_BATCH_POOL
__device__ coreb::ExecFinish follower_finish_step;
#endif

extern "C" __global__ void tc_live_follower_exec_mode(uint32_t mode, uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  if (mode <= 3 && !local.rows) {
    follower_exec_mode = mode;
    if (!local.role) leader_fallback_profile = true;
  }
  out[0] = follower_exec_mode;
  out[1] = follower_jobs;
  out[2] = follower_run_ns;
  out[3] = follower_copy_ns;
  out[4] = follower_finish_ns;
#if TC_CB_DEFER_GRANT_PROOF
  out[5] = follower_deferred_attempts;
  out[6] = follower_deferred_restarts;
#else
  out[5] = out[6] = 0;
#endif
}

#if TC_CB_TERM_ACK_LOOKAHEAD
#if TC_CB_FOREGROUND_PROJECTION
extern "C" __global__ void tc_live_foreground_projection(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 1 && !local.rows) ack_lookahead::foreground_only = mode;
  out[0] = ack_lookahead::foreground_only;
  out[1] = ack_lookahead::skipped;
}
#endif
extern "C" __global__ void tc_live_ack_lookahead_stats(uint32_t enable, uint64_t* out) {
  if (blockIdx.x || threadIdx.x || !local.queue) return;
  if (enable <= ack_lookahead::MARKET_FIRST && !local.rows && local.role < N) {
    ack_lookahead::placement = enable;
    local.queue->ack_lookahead_enabled = enable != 0;
    ack_lookahead::descriptors = enable ? local.queue->ack_bodies : nullptr;
  }
  out[0] = ack_lookahead::descriptors != nullptr;
  out[1] = ack_lookahead::available;
  out[2] = ack_lookahead::unavailable;
  out[3] = ack_lookahead::waves[ack_lookahead::MARKET] + ack_lookahead::waves[ack_lookahead::ROOT];
  out[4] = ack_lookahead::checked;
  out[5] = ack_lookahead::hits[ack_lookahead::MARKET] + ack_lookahead::hits[ack_lookahead::ROOT];
  out[6] = ack_lookahead::negatives;
  out[7] = ack_lookahead::waves[ack_lookahead::MARKET];
  out[8] = ack_lookahead::waves[ack_lookahead::ROOT];
  out[9] = ack_lookahead::hits[ack_lookahead::MARKET];
  out[10] = ack_lookahead::hits[ack_lookahead::ROOT];
  out[11] = ack_lookahead::placement;
}
#endif

static __device__ __noinline__ void execute_commit(parallel::GridGroup g, bool lookahead = false) {
  if (!local.queue || local.error) return;
  const uint64_t seq=local.consumed; auto& item=local.queue->items[seq%mb::SLOTS];
  if (!g.rank()) {
    local.job=0;
    if (atomicAdd(&item.phase,0u)==mb::CHECKED && output_room()) {
      __threadfence(); auto& lane=tc_cb[local.role]; const auto j=local.next;
      if (!next_item(item,mb::CHECKED) ||
#if TC_CB_100K_SCALE
          item.market_slot!=active_market_slot || item.market_id!=MARKET ||
#endif
          j>=local.path.count || (!TC_CB_TERM_RANGE_RING && local.rows>=RECORD_LIMIT) ||
          !term_same_anchor(local.applied,local.path.anchors[j]) || lane.executed_position!=local.applied.position ||
          lane.q_live || lane.exec_busy || batch::tc_batch.phase!=batch::EMPTY) { fail(item,3); }
      else {
        const auto& r=item.ranges[j]; const auto& target=local.path.anchors[j+1];
        const auto n=item.body[j].count;
#if TC_CB_TERM_EAGER_EXEC
        if (lookahead) {
          // Every remaining range in this proof already has a verified seal.
          // Request the first range beyond it before starting canonical work.
          auto& p = local.queue->preview;
          const uint32_t next = local.rows + (local.path.count - j) + 1;
          atomicMax(&p.requested, next);
          if (atomicAdd(&p.phase, 0u) == mb::PREVIEW_READY) {
            __threadfence();
            if (p.ordinal < next) atomicExch(&p.phase, mb::PREVIEW_COPIED);
          }
        }
#endif
        // Only this one range owns the private staging span during the worker.
        auto& ring=validator.ring; ring.head=r.end; ring.floor=r.begin; ring.size=n; ring.slots=frames[0];
        auto& input=lane.queue[lane.q_tail%EXEC_QUEUE]; input={};
        input.events.at=frames[0]; input.events.ring=&ring; input.events.start=r.begin; input.events.count=n; input.count=n;
        input.node.position=target.position; input.node.view=target.term; input.node.market=MARKET;
        copy32(input.node.id,target.id); copy32(input.node.parent,r.parent);
        ++lane.q_tail; ++lane.q_live; lane.queued_position=target.position;
        if (!exec_queue(validator)) fail(item,4);
        else {
          local.results[local.rows].start_ns=now_ns();
          local.job = frames_loaded_seq == item.sequence && frames_loaded_j == j ? 1 : 2;
        }
      }
    }
  }
  g.sync(); if (!local.job) return;
  if (local.job == 2) {
    const uint32_t j = local.next;
    // Body offsets were verified at acceptance. Its pin stays held until
    // APPLIED; group replies use the roots saved from that verification.
#if TC_CB_TERM_EAGER_EXEC
    if (local.private_mode && j < local.keep) {
      // A standalone execute can consume a checked private prefix directly,
      // without publish_private. Its reply tree was never saved at acceptance.
      if (!materialize(item.body[j], item.ranges[j], j, g) ||
          !equal(local.seals[j].root, item.ranges[j].orders, 32)) atomicOr(&local.bad, 1u);
    } else
#endif
    {
      for (uint32_t i = g.rank(); i < item.body[j].count; i += g.size())
        if (!materialize_row<false>(item.body[j], i)) atomicOr(&local.bad, 1u);
    }
    g.sync();
    if (!g.rank()) {
      if (local.bad) fail(item, 2);
      frames_loaded_seq = item.sequence;
      frames_loaded_j = j;
    }
    g.sync();
    if (local.error) return;
  }
  const bool follower = local.role > 0 && local.role < N;
  const bool measured = follower || (!local.role && leader_fallback_profile);
  const uint32_t mode = measured ? follower_exec_mode : 0u;
  const bool defer = (mode & FOLLOWER_DEFER_GRANTS) && local.rows != 0;
  uint64_t started = 0, ran = 0, copied = 0;
  if (measured && !g.rank()) started = now_ns();
  // run_exec_job(true) changes only grant discovery and proof scheduling.
  // A failing provisional verdict resets the candidate and rebuilds the
  // ordinary grant index before any bank, receipt or rolling publication.
#if TC_CB_CUT_BANK_AHEAD
  if (!g.rank()) offer_future_bank();
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
  if (!g.rank() && ack_lookahead::descriptors)
    ack_lookahead::next_ordinal = local.rows + 1;
#endif
  run_exec_job<Validator, (TC_CB_FROZEN_TRADE_FACTS != 0)>(g, defer, !local.role && leader_fallback_profile);
  g.sync();
  if (measured && !g.rank()) ran = now_ns();
#if TC_CB_TERM_EXTERNAL_API
  if (api_results) {
    bool saved_groups = item.range_count > 1;
#if TC_CB_TERM_EAGER_EXEC
    if (local.private_mode && local.next < local.keep) saved_groups = false;
#endif
    copy_api_results(g, api_results->produced, local.next, saved_groups);
  }
  g.sync();
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
  copy_witnesses(g);
  g.sync();
#endif
  if (measured && !g.rank()) copied = now_ns();
#if TC_BATCH_POOL
  if (mode & FOLLOWER_GRID_FINISH) exec_finish_grid(validator, g, follower_finish_step);
  else
#endif
  if (!g.rank()) exec_finish(validator);
  if (!g.rank()) {
    if (measured) {
      const uint64_t done = now_ns();
      ++follower_jobs;
      follower_run_ns += ran - started;
      follower_copy_ns += copied - ran;
      follower_finish_ns += done - copied;
    }
    const uint32_t j=local.next; const auto& target=local.path.anchors[j+1];
    const auto* r=result_newest(tc_cb[local.role]);
    if (validator.error || !r || !r->valid || r->position!=target.position || !equal(r->node,target.id,32) ||
        r->applied+r->refused!=item.body[j].count) { fail(item,5); return; }
    local.mailbox_observed[local.rows]=local.ready_observed_ns;
    auto& row=local.results[local.rows++];
    row.sequence=item.sequence; row.accepted_ns=item.accepted_ns; row.copied_ns=item.copied_ns; row.finish_ns=now_ns(); row.ordered=r->position; row.executed=r->executed;
    row.applied=r->applied; row.refused=r->refused; copy32(row.node,r->node); copy32(row.state_root,r->state_root);
    copy32(row.receipt_root,r->receipt_root); copy32(row.result_digest,r->digest);
#if TC_CB_CHAIN_RECEIPT_ROOTS
    const auto& front=tc_rolling_frontier[local.role];
    if (front.tree.size!=r->position || front.applied!=r->executed || !equal(front.anchor,r->node,32)) { fail(item,6); return; }
    merkle::transcript_tree(front.tree,row.rolling_root);
#endif
#if TC_MARKET_TRANSFER
    transfer_journal::publish(live_committed(validator),row);
#endif
    publish_result(local.rows-1,row);
#if TC_CB_TERM_EXTERNAL_API
    if (api_results) {
      const uint32_t k=api_results->produced;
      api_results->ranges[k%api::OUTBOX_SLOTS].count=item.body[j].count;
      publish_api_results(k + 1);
    }
#endif
#if TC_CB_TERM_LIVE_RECEIPTS
    if (receipts) {
      const uint32_t k = receipts->produced;
      auto& result = receipts->range[k % rw::SEND_SLOTS];
      result.begin = local.applied.position;
      result.prefix = {row.ordered, row.executed, target.term, {}, {}};
      copy32(result.prefix.anchor, row.node);
      copy32(result.prefix.root, row.rolling_root);
      __threadfence(); atomicExch(&receipts->produced, k + 1);
    }
#endif
    local.applied=target; ++local.next;
#if TC_CB_TERM_EAGER_EXEC
    if (local.private_mode) mark_save(local.rows, target);
#endif
    if (local.next==local.path.count) {
      item.applied_ns=now_ns(); ++local.consumed; __threadfence();
      if (!item.copied) atomicExch(&item.copied, 1u);
      atomicExch(&item.phase,mb::APPLIED);
    }
  }
}

extern "C" __global__ void tc_live_sink_execute() {
  execute_commit(parallel::GridGroup{nullptr});
}

extern "C" __global__ void tc_live_sink_commit_turn() {
  const parallel::GridGroup g{nullptr};
  accept_commit(g);
  g.sync();
  execute_commit(g);
}
