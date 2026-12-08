extern "C" __global__ void tc_live_sink_fast_commit_mode(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  auto& s = fast_private_commit::state;
  if (mode && mode <= 2 && !local.rows && local.private_mode && !local.role && api_results)
    s.mode = mode;
  out[0] = s.mode;
  out[1] = s.attempts;
  out[2] = s.claimed;
  out[3] = s.checked;
  out[4] = s.published;
  out[5] = s.max_hold_ns;
}

extern "C" __global__ void tc_live_sink_fast_commit() {
  using namespace fast_private_commit;
  if (blockIdx.x || blockDim.x != TermVerifyBlock<N>::threads || blockDim.y != 1 || blockDim.z != 1)
    return;
  __shared__ uint32_t owned, eligible, valid_path;
  __shared__ uint64_t claimed_ns, observed;
  __shared__ mb::Item* input;
  if (!threadIdx.x) {
    owned = eligible = 0;
    if (state.mode) {
      ++state.attempts;
      auto lease = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(state.window);
      uint32_t expected = AVAILABLE;
      owned = lease.compare_exchange_strong(expected, OWNED, cuda::memory_order_acq_rel);
      if (owned) {
        ++state.claimed;
        claimed_ns = now_ns();
        input = &local.queue->items[local.consumed % mb::SLOTS];
        if (ready(*input)) {
          observed = now_ns();
          eligible = term_wire::read_proof(input->proof, input->wire_size, committee.genesis,
              MARKET, state.proof.header, state.proof.certificate) &&
              state.proof.header.phase == TERM_COMMIT && term_same_anchor(state.proof.header.target, input->target);
        }
      }
    }
  }
  __syncthreads();
  if (!owned) return;
  if (eligible) {
    auto& item = *input;
    if (threadIdx.x < 32) {
      const auto* seals = row_span(local.private_seals, local.rows, item.range_count, private_seal_span);
      __syncwarp();
      const bool valid = term_execution_path(committee.genesis, MARKET, local.applied, item.target,
          item.ranges, seals, item.range_count, state.path);
      const uint32_t index = threadIdx.x;
      const bool exact = valid && (index >= item.range_count ||
          private_anchor_matches(local.results[local.rows + index], state.path.anchors[index + 1],
                                 item.body[index].count));
      const bool all = __all_sync(0xffffffff, exact);
      if (!index) valid_path = all;
    }
    const bool valid_proof = term_verify_prefix_block<N>(committee, MARKET, TERM_COMMIT,
        item.target, state.proof.certificate, state.verify);
    __syncthreads();
    if (!threadIdx.x && valid_path && valid_proof && api_results->produced == local.rows) {
      state.checked_sequence = item.sequence;
      ++state.checked;
      if (state.mode == 2) {
        const auto before = local.rows;
        local.ready_observed_ns = observed;
        local.path = state.path;
        local.next = 0;
        item.copied_ns = now_ns();
        __threadfence();
        atomicExch(&item.copied, 1u);
        atomicExch(&item.phase, mb::CHECKED);
        publish_private();
        state.published += local.rows - before;
      }
    }
  }
  if (!threadIdx.x) {
    const auto held = now_ns() - claimed_ns;
    if (held > state.max_hold_ns) state.max_hold_ns = held;
    release();
  }
}
