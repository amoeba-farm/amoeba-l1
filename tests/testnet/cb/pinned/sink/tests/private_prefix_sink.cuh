#include "fast_private_commit.cuh"

// One sink owns this provisional chain. Its results become visible only
// after the independent, ordinary COMMIT mailbox verifier checks the prefix.
TC_FN bool private_room() {
  // The state ring must still hold the public state and every private row's
  // (core_b_live_sink.cu, Mark): at most LIVE_STATE_BANKS - 1 rows ahead.
  return (TC_CB_TERM_RANGE_RING ? local.private_rows - local.rows + 1 < RECORD_LIMIT : local.private_rows < RECORD_LIMIT) &&
      local.private_rows - atomicAdd(&api_results->released, 0u) < api::OUTBOX_SLOTS &&
      (!local.discard_ready || local.private_rows - local.rows + 1 < LIVE_STATE_BANKS);
}

#if TC_LIVE_SINK_SPEC_FAULT
// Fault injection for the fixture-level competing-COMMIT trial, never in a normal
// build (-DTC_LIVE_SINK_SPEC_FAULT=k): every k-th preview ordinal is executed
// privately in another valid order, adjacent requests of two different accounts
// swapped at up to 16 places, with that order's own root and anchor. The agreed
// COMMIT then carries the original order, so this private row always loses.
static __device__ __noinline__ void spec_fault(const mb::Preview& p, bool copied, parallel::GridGroup g) {
  const uint32_t count = p.body.count;
  if (!g.rank()) {
    local.faulted = 0;
    if (copied && p.ordinal % TC_LIVE_SINK_SPEC_FAULT == 0 && equal(local.seals[0].root, p.range.orders, 32)) {
      uint32_t swaps = 0;
      for (uint32_t i = 3; i + 1 < count && swaps < 16; i += 509) {
        auto& a = frames[0][i];
        auto& b = frames[0][i + 1];
        if (a.length < 76 || b.length < 76 || auth::read32(a.bytes + 72) == auth::read32(b.bytes + 72)) continue;
        const uint32_t n = max(a.length, b.length);
        for (uint32_t k = 0; k < n; ++k) { const uint8_t t = a.bytes[k]; a.bytes[k] = b.bytes[k]; b.bytes[k] = t; }
        const uint32_t length = a.length; a.length = b.length; b.length = length;
        for (uint32_t k = 0; k < 32; ++k) {
          const uint8_t t = leaves[i][k]; leaves[i][k] = leaves[i + 1][k]; leaves[i + 1][k] = t;
        }
        ++swaps;
      }
      local.faulted = swaps != 0;
    }
  }
  g.sync();
  if (!local.faulted) return;
  for (uint32_t level = 1; count >> level; ++level) {
    window_level(leaves, nodes, count, level, g.rank(), g.size());
    g.sync();
  }
  if (!g.rank()) {
    window_range(leaves, nodes, count, 0, count, local.seals[0].root);
    local.fault_range = p.range;
    copy32(local.fault_range.orders, local.seals[0].root);
    if (!term_range_anchor(committee.genesis, MARKET, p.prior, local.fault_range, local.fault_target)) local.error = 28;
    ++spec_faults;
  }
  g.sync();
}
#endif

static __device__ __noinline__ void execute_private(parallel::GridGroup g) {
  auto& p = local.queue->preview;
  if (!g.rank()) {
    const uint32_t want = local.private_rows + 1;
    local.job = 0;
    atomicMax(&p.requested, want);
    if (atomicAdd(&p.phase, 0u) == mb::PREVIEW_READY) {
      __threadfence();
      if (p.ordinal < want) atomicExch(&p.phase, mb::PREVIEW_COPIED);
      else if (p.ordinal == want && private_room() &&
               !next_item(local.queue->items[local.consumed % mb::SLOTS], mb::CHECKED)) {
        TermAnchor target{};
        // A preview built on another parent than the private tip (it follows a
        // range this sink has executed differently) is only dropped: agreement
        // brings that range's bodies with its COMMIT.
        if (local.discard_ready && !term_same_anchor(p.prior, local.private_anchor)) {
          ++local.private_stale;
          atomicExch(&p.phase, mb::PREVIEW_COPIED);
        } else if (!term_same_anchor(p.prior, local.private_anchor) ||
            !term_range_anchor(committee.genesis, MARKET, p.prior, p.range, target) ||
            !term_same_anchor(target, p.target)) local.error = 20;
        else { local.bad = 0; local.job = 1; }
      }
    }
  }
  g.sync();
  if (!local.job) return;

  const uint32_t index = local.private_rows;
#if TC_CB_TERM_MAILBOX_BODY_GROUPS && TC_LIVE_SINK_SPEC_FAULT
  auto body = p.body;
  // The competing-COMMIT fixture changes individual leaves.
  if (p.ordinal % TC_LIVE_SINK_SPEC_FAULT == 0) body.verified_groups = 0;
#else
  const auto& body = p.body;
#endif
  if (!g.rank()) { frames_loaded_seq = UINT64_MAX; local.preview_seal.orders = 0; }
  const bool copied = materialize(body, p.range, 0, g);
#if TC_LIVE_SINK_SPEC_FAULT
  spec_fault(p, copied, g);
#endif
  if (!g.rank()) {
    auto& lane = tc_cb[local.role];
    TermRange range = p.range;
    TermAnchor target = p.target;
#if TC_LIVE_SINK_SPEC_FAULT
    if (local.faulted) { range = local.fault_range; target = local.fault_target; }
#endif
    // The bank this execution writes must not hold the public state.
    const auto* published = public_mark();
    local.job = 0;
    if (!copied || !equal(local.seals[0].root, range.orders, 32) ||
        lane.executed_position != local.private_anchor.position ||
        lane.q_live || lane.exec_busy || batch::tc_batch.phase != batch::EMPTY) {
      local.error = 21;
    } else if (local.discard_ready && (!published || live_bank_next(live_state_bank) == published->bank)) {
      local.error = 27;
    } else {
#if TC_CB_TERM_MAILBOX_BODY_GROUPS
      parallel_bodies::preview_groups_reused += body.group_address() != 0;
#endif
      local.private_seals[index] = local.seals[0];
      local.private_ranges[index] = range;
      local.private_target = target;
      auto& ring = validator.ring;
      ring.head = p.range.end; ring.floor = p.range.begin;
      ring.size = p.body.count; ring.slots = frames[0];
      auto& input = lane.queue[lane.q_tail % EXEC_QUEUE];
      input = {};
      input.events.at = frames[0]; input.events.ring = &ring;
      input.events.start = p.range.begin; input.events.count = p.body.count;
      input.count = p.body.count;
      input.node.position = target.position; input.node.view = target.term;
      input.node.market = MARKET;
      copy32(input.node.id, target.id);
      copy32(input.node.parent, p.prior.id);
      ++lane.q_tail; ++lane.q_live; lane.queued_position = p.target.position;
      if (exec_queue(validator)) {
        local.private_started[index] = now_ns();
        local.job = 1;
        atomicMax(&p.requested, p.ordinal + 1);
      } else local.error = 22;
    }
    __threadfence();
    atomicExch(&p.phase, mb::PREVIEW_COPIED);
  }
  g.sync();
  if (!local.job) return;

  if (!g.rank()) fast_private_commit::open();
#if TC_CB_CUT_BANK_AHEAD
  if (!g.rank()) offer_future_bank();
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
  // index names the private row retained by this sink. A stale private
  // parent cannot lend a verdict to different bytes or a different key.
  if (!g.rank() && ack_lookahead::descriptors) ack_lookahead::next_ordinal = index + 1;
#endif
  run_exec_job<Validator, (TC_CB_FROZEN_TRADE_FACTS != 0)>(g, true, false, true);
  g.sync();
  copy_api_results(g, index, 0);
  g.sync();
  if (!g.rank()) fast_private_commit::close();
#if TC_BATCH_POOL
  exec_finish_grid(validator, g, local.private_finish_step);
#else
  if (!g.rank()) exec_finish(validator);
#endif
  if (!g.rank()) {
    const auto* result = result_newest(tc_cb[local.role]);
    const auto& target = local.private_target;
    if (validator.error || !result || !result->valid || result->position != target.position ||
        !equal(result->node, target.id, 32) ||
        result->applied + result->refused != local.private_seals[index].orders) {
      local.error = 23;
      return;
    }
    auto& row = local.results[index];
    row.ordered = result->position; row.executed = result->executed;
    row.applied = result->applied; row.refused = result->refused;
    copy32(row.node, result->node); copy32(row.state_root, result->state_root);
    copy32(row.receipt_root, result->receipt_root); copy32(row.result_digest, result->digest);
#if TC_CB_CHAIN_RECEIPT_ROOTS
    const auto& front = tc_rolling_frontier[local.role];
    if (front.tree.size != row.ordered || front.applied != row.executed ||
        !equal(front.anchor, row.node, 32)) { local.error = 24; return; }
    merkle::transcript_tree(front.tree, row.rolling_root);
#endif
    local.private_anchor = target;
    local.private_finished[index] = now_ns();
    ++local.private_rows;
    mark_save(local.private_rows, target);
    if (local.private_rows - local.rows > local.private_depth_max)
      local.private_depth_max = local.private_rows - local.rows;
  }
}

// Trial work belongs to the execution grid. The independent COMMIT verifier alone
// can make its result public. At most one already available row gets this priority.
__device__ bool ready_preview_priority, prioritize_ready_preview;
__device__ uint64_t ready_preview_sequence, ready_preview_ordinal;
__device__ uint64_t ready_preview_candidates, ready_preview_chosen, ready_preview_finished, ready_preview_promoted;

TC_FN bool matching_ready_preview() {
  if (!local.private_mode || !local.discard_ready || local.role || local.error || !local.queue ||
      !local.rows || local.private_rows!=local.rows || !private_room() || !output_room() ||
      !term_same_anchor(local.private_anchor,local.applied)) return false;
  auto window=cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(fast_private_commit::state.window);
  if (window.load(cuda::memory_order_acquire)!=fast_private_commit::CLOSED) return false;
  auto& item=local.queue->items[local.consumed%mb::SLOTS];
  if (atomicAdd(&item.phase,0u)!=mb::READY) return false;
  __threadfence();
  if (!next_item(item,mb::READY) || item.sequence==ready_preview_sequence || item.range_count!=1 ||
      !term_same_anchor(item.prior,local.applied)) return false;
  ++ready_preview_candidates;
  auto& preview=local.queue->preview;
  if (atomicAdd(&preview.phase,0u)!=mb::PREVIEW_READY) return false;
  __threadfence();
  return preview.ordinal==local.rows+1 && preview.body.count==item.body[0].count &&
      preview.body.size==item.body[0].size && same_range(preview.range,item.ranges[0]) &&
      term_same_anchor(preview.prior,item.prior) && term_same_anchor(preview.target,item.target);
}

extern "C" __global__ void tc_live_sink_ready_preview_priority(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode<=1 && !local.rows && local.private_mode && local.discard_ready && !local.role)
    ready_preview_priority=bool(mode);
  out[0]=ready_preview_priority;
  out[1]=ready_preview_candidates;
  out[2]=ready_preview_chosen;
  out[3]=ready_preview_finished;
  out[4]=ready_preview_promoted;
}

TC_FN void publish_private() {
  auto& item = local.queue->items[local.consumed % mb::SLOTS];
  if (!next_item(item, mb::CHECKED)) return;
  while (local.next < local.path.count && local.rows < local.private_rows) {
    const uint32_t index = local.rows;
    const uint32_t member = local.next;
    const auto& target = local.path.anchors[member + 1];
    auto& row = local.results[index];
    if (!term_same_anchor(local.applied, local.path.anchors[member]) ||
        !private_anchor_matches(row, target, item.body[member].count) || api_results->produced != index) {
      fail(item, 25);
      return;
    }
    local.mailbox_observed[index] = local.ready_observed_ns;
    row.sequence = item.sequence; row.accepted_ns = item.accepted_ns; row.copied_ns = item.copied_ns;
    row.start_ns = row.finish_ns = now_ns();
    api_results->ranges[index % api::OUTBOX_SLOTS].count = item.body[member].count;
#if TC_MARKET_TRANSFER
    const auto& mark=marks[(index+1)%LIVE_STATE_BANKS];
    if (mark.tag!=index+1 || mark.bank>=LIVE_STATE_BANKS) { fail(item,25); return; }
    transfer_journal::publish(live_bank(validator,mark.bank),row);
#endif
    publish_result(index, row);  // the result board (decision 3): the promoted row is this range's result
    local.applied = target;
    ++local.rows; ++local.next; ++local.private_promoted;
    if (ready_preview_priority && item.sequence==ready_preview_sequence && local.rows==ready_preview_ordinal)
      ++ready_preview_promoted;
    publish_api_results(index + 1);
  }
  if (local.next == local.path.count) {
    item.applied_ns = now_ns();
    ++local.consumed;
    __threadfence();
    if (!item.copied) atomicExch(&item.copied, 1u);
    atomicExch(&item.phase, mb::APPLIED);
  }
}

#include "fast_private_commit_kernel.cuh"

extern "C" __global__ void tc_live_sink_private_prefix(uint32_t mode, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
#if !TC_CB_CHECK_BEFORE_MATCH
  if (mode == 1 && !local.rows && !local.private_rows && local.role == 0 && api_results) {
#if TC_CB_TERM_LIVE_RECEIPTS
    if (receipts) { result[0] = 0; return; }
#endif
#if TC_MARKET_TRANSFER
    if (live_state_bank_mode!=1 || LIVE_STATE_BANKS<=2) { result[0]=0; return; }
#endif
    local.private_mode = true;
    local.private_anchor = local.applied;
    // Discard and continue needs the bank ring (state bank mode 1). Otherwise a
    // losing private row still stops the sink (error 2), as before.
    local.discard_ready = live_state_bank_mode == 1 && LIVE_STATE_BANKS > 2;
    mark_save(0, local.applied);
  }
#endif
  result[0] = local.private_mode;
  result[1] = local.private_promoted;
  result[2] = local.private_rows;
}

extern "C" __global__ void tc_live_sink_private_trace(uint64_t* result) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, index = rows_held_from() + i;  // ring: from the lowest held row
  if (index < local.rows) {
    result[2 * i] = local.private_started[index];
    result[2 * i + 1] = local.private_finished[index];
  }
}

extern "C" __global__ void tc_live_sink_private_gate_kat(uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  Row row{};
  TermAnchor anchor{};
  row.ordered = anchor.position = 16392;
  row.applied = 8191; row.refused = 1;
  row.node[16] = anchor.id[16] = 97;
  uint64_t accepted = private_anchor_matches(row, anchor, 8192);
  anchor.id[16] ^= 1;
  accepted |= uint64_t(private_anchor_matches(row, anchor, 8192)) << 1;
  anchor.id[16] ^= 1;
  ++anchor.position;
  accepted |= uint64_t(private_anchor_matches(row, anchor, 8192)) << 2;
  --anchor.position;
  accepted |= uint64_t(private_anchor_matches(row, anchor, 8191)) << 3;
  result[0] = accepted;
}
