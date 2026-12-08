// Part of core_b_live_sink.cu, included only from there, in order (at file scope, under TC_CB_TERM_EAGER_EXEC).
// Holds: pipeline_turn, the joint comb kernels, tc_live_sink_pipeline_turn and tc_live_sink_pipeline_drain
// with their statistics.

TC_FN void pipeline_turn(parallel::GridGroup g) {
#if TC_CB_TERM_EXTERNAL_API
  if (ready_preview_priority) {
    if (!g.rank()) {
      prioritize_ready_preview=matching_ready_preview();
      if (prioritize_ready_preview) {
        ready_preview_sequence=local.consumed+1;
        ready_preview_ordinal=local.rows+1;
        ++ready_preview_chosen;
      }
    }
    g.sync();
    if (prioritize_ready_preview) {
      execute_private(g);
      g.sync();
      if (!g.rank() && local.private_rows==ready_preview_ordinal) ++ready_preview_finished;
      g.sync();
    }
  }
#endif
  accept_commit(g);
  g.sync();
#if TC_CB_TERM_EXTERNAL_API
  if (local.private_mode) {
    auto& item = local.queue->items[local.consumed % mb::SLOTS];
    // rank zero promotes all existing work for this certificate, then the
    // normal engine handles at most one remaining uncached range this turn.
    if (!g.rank()) {
      local.copied = 0;
      if (next_item(item, mb::CHECKED)) {
        local.copied = 1;
        publish_private();
        if (item.phase != mb::CHECKED || local.error) local.copied = 2;
      }
    }
    g.sync();
    if (local.copied == 1) {
      execute_commit(g, true);
      g.sync();
      if (!g.rank()) {
        local.private_rows = local.rows;
        local.private_anchor = local.applied;
      }
      g.sync();
    } else if (!local.copied && !local.error) {
      execute_private(g);
      g.sync();
    }
  } else
#endif
  {
    execute_commit(g, true);
    g.sync();
  }
#if TC_CB_INGRESS_AUTH
  publish_ingress_keys(g);
#endif
#if TC_CB_LAZY_KEY_TABLES
  if (!local.error && local.rows) {
    const auto* pmark = local.private_mode ? public_mark() : nullptr;
    if (!local.private_mode || (pmark && pmark->bank < LIVE_STATE_BANKS)) {
      const auto& pstate = pmark ? live_bank(validator, pmark->bank) : live_committed(validator);
      auth::lazy_promote_new_sessions(pstate, workload.scratch,
          uint32_t(sizeof(workload.scratch) / sizeof(workload.scratch[0])), g
#if TC_CB_100K_SCALE
          , &market_slots[active_market_slot].lazy_promoted_through
#endif
          );
    }
  }
#if TC_CB_INGRESS_AUTH
  publish_ingress_hot_tables(g);
#endif
#endif
#if TC_ED25519_JOINT_COMB && !TC_CB_LAZY_KEY_TABLES
  // The key snapshot reads the public state, never a private row's.
  const auto* published = public_mark();
  const auto& opening = published ? live_bank(validator, published->bank) : live_committed(validator);
  if (tc_joint_enabled && tc_joint_snapshot_signal && !tc_joint_snapshot_count &&
      local.rows && opening.session_count && !local.error) {
    const uint32_t count = min(opening.session_count, JOINT_SESSIONS);
    for (uint32_t k = 0; k < count; ++k) {
      if (!g.rank()) {
        const auto& session=opening.sessions[k];
        tc_opening_key_gen[k]={session.id,session.granted_at,session.account};
      }
      auto* dest = reinterpret_cast<uint8_t*>(&tc_joint_snapshot[k]);
      const auto* source = reinterpret_cast<const uint8_t*>(&opening.sessions[k].table);
      for (uint32_t i = g.rank(); i < sizeof(tc_joint_snapshot[k]); i += g.size()) dest[i] = source[i];
    }
    g.sync();
    if (!g.rank()) {
      tc_joint_snapshot_count = count;
      auto& signal = *tc_joint_snapshot_signal;
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(signal).store(1, cuda::memory_order_release);
    }
    g.sync();
  }
#endif
  checkpoint_turn(g);
  if (!local.private_mode) speculate(g, true);
}

#if TC_ED25519_JOINT_COMB
extern "C" __global__ void tc_live_sink_prepared_arithmetic(uint32_t mode, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.rows && tc_key_radix8 && tc_private_key_workspace && mode <= 2) tc_prepared_arithmetic = mode;
  result[0] = tc_prepared_arithmetic;
}

extern "C" __global__ void tc_live_sink_private_key_workspace(uint32_t enabled, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  if (!local.rows && tc_key_radix8) tc_private_key_workspace = enabled != 0;
  result[0] = tc_private_key_workspace;
}

extern "C" __global__ void tc_live_key_radix8(uint32_t mode,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode<=1 && !local.rows) tc_key_radix8=mode;
  out[0]=tc_key_radix8; out[1]=tc_key_radix_hits;
}
extern "C" __global__ void tc_live_joint_comb_mode(uint32_t enabled) {
  if (!blockIdx.x && !threadIdx.x && !local.rows) tc_joint_enabled = enabled != 0;
}
extern "C" __global__ void tc_live_joint_row_signal(uint32_t* signal) {
  if (!blockIdx.x && !threadIdx.x && !local.rows) tc_joint_snapshot_signal = signal;
}

extern "C" __global__ void tc_live_joint_build_rows() {
#if !TC_CB_LAZY_KEY_TABLES
  if (!tc_joint_snapshot_signal ||
      !cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*tc_joint_snapshot_signal)
          .load(cuda::memory_order_acquire)) return;
  const uint32_t key = blockIdx.x / joint_ed::ROWS, row = blockIdx.x % joint_ed::ROWS;
  if (key >= tc_joint_snapshot_count) return;
  if(tc_key_radix8) joint_ed::prepare_key_radix8_row(tc_wide_key_rows[key][row],tc_joint_snapshot[key],row);
  else joint_ed::prepare_row(tc_joint_rows[key][row], tc_joint_snapshot[key], row);
  if (!threadIdx.x && cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(tc_joint_row_count[key])
      .fetch_add(1, cuda::memory_order_acq_rel) + 1 == joint_ed::ROWS) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(tc_joint_ready)
        .fetch_or(1u << key, cuda::memory_order_acq_rel);
  }
#endif
}

extern "C" __global__ void tc_live_joint_comb_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0] = __popc(joint_ready_mask());
}
#endif

extern "C" __global__ void tc_live_sink_pipeline_turn() {
  pipeline_turn(parallel::GridGroup{nullptr});
}

TC_FN bool pipeline_work_ready() {
  if (!local.queue || local.error) return false;
  auto& item = local.queue->items[local.consumed % mb::SLOTS];
  const auto phase = atomicAdd(&item.phase, 0u);
  if (phase == mb::READY) return true;
  if (phase == mb::CHECKED) return output_room();
  auto& p = local.queue->preview;
  if (!local.rows || atomicAdd(&p.phase, 0u) != mb::PREVIEW_READY) return false;
#if TC_CB_TERM_EXTERNAL_API
  if (local.private_mode) {
    __threadfence();
    const auto want = local.private_rows + 1;
    return p.ordinal < want || (p.ordinal == want && private_room());
  }
#endif
  __threadfence();
  const auto want = local.rows + 1;
  // The sink can retire a stale pin or start private work on its exact parent.
  return p.ordinal < want || (p.ordinal == want && term_same_anchor(p.prior, local.applied));
}

#if TC_CB_TERM_EXECUTION_NOTICE
__device__ uint64_t continuation_notice;

extern "C" __global__ void tc_live_sink_execution_notice(uint64_t* address) {
  if (!blockIdx.x && !threadIdx.x && !local.rows) execution_notice::words = address;
}

TC_FN void announce_continuation(parallel::GridGroup group) {
  if (!group.rank() && execution_notice::words && pipeline_work_ready())
    execution_notice::signal(execution_notice::CONTINUE, ++continuation_notice);
}
#endif

extern "C" __global__ void tc_live_sink_pipeline_drain(uint32_t turns) {
  const parallel::GridGroup g{nullptr};
  for (uint32_t turn = 0; turn < turns; ++turn) {
    if (!g.rank()) {
      if (!turn) ++local.drain_launches;
      if (local.proof_tail && turn + 1 == turns)
        local.tail_sequence = local.consumed + 1;
      local.drain_ready = pipeline_work_ready();
      if (local.drain_ready) {
        ++local.drain_turns;
        if (turn) ++local.drain_followups;
      }
    }
    g.sync();
    if (!local.drain_ready) {
#if TC_MARKET_TRANSFER
      // An idle chain still takes an asked background checkpoint: shared USDC publishes a debit's fact only once a
      // certified checkpoint holds it (bundle/driver/bridge_validators.py covered), and with no further work the
      // checkpoint would wait for the next range. The committed state is stable here (nothing executes).
      checkpoint_turn(g);
#endif
      return;
    }
    pipeline_turn(g);
    g.sync();
  }
  if (local.private_mode || !turns || !local.proof_tail) {
#if TC_CB_TERM_EXECUTION_NOTICE
    announce_continuation(g);
#endif
    return;
  }
  for (uint32_t i = 0; i < mb::RANGES; ++i) {
    if (!g.rank()) {
      auto& item = local.queue->items[local.consumed % mb::SLOTS];
      local.drain_ready = local.consumed + 1 == local.tail_sequence &&
        next_item(item, mb::CHECKED) &&
        local.next && local.next < local.path.count && local.path.count == item.range_count &&
        output_room();
    }
    g.sync();
    if (!local.drain_ready) {
#if TC_CB_TERM_EXECUTION_NOTICE
      announce_continuation(g);
#endif
      return;
    }
    const auto before = local.rows;
    g.sync();
    execute_commit(g, true);
    g.sync();
    if (before == local.rows) {
#if TC_CB_TERM_EXECUTION_NOTICE
      announce_continuation(g);
#endif
      return;
    }
    if (!g.rank()) ++local.tail_ranges;
    g.sync();
  }
#if TC_CB_TERM_EXECUTION_NOTICE
  announce_continuation(g);
#endif
}

extern "C" __global__ void tc_live_sink_proof_tail_enable() {
  if (!blockIdx.x && !threadIdx.x) local.proof_tail = 1;
}

extern "C" __global__ void tc_live_sink_proof_tail_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) out[0] = local.tail_ranges;
}

extern "C" __global__ void tc_live_sink_drain_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = local.drain_launches; out[1] = local.drain_turns; out[2] = local.drain_followups;
}
