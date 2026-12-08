extern "C" __global__ void tc_term_funded_wait_echo_compare(
    uint32_t k,uint64_t generation,ArchiveWaitEcho* echo,uint32_t stored) {
  if (!archive_wait_echo || !k || k>=open_count() || !range_ring::writable(k)) return;
  auto& job=archive_echo_jobs[k];
  const uint32_t rank=blockIdx.x*blockDim.x+threadIdx.x, width=blockDim.x*gridDim.x;
  const auto* readback=reinterpret_cast<const uint8_t*>(echo+1);
  const bool projected=stored!=job.bytes;
  if (!rank) job.started_at=now_ns();
  const auto ready=cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(echo->ready)
      .load(cuda::memory_order_acquire);
  bool bad=ready!=generation || !job.native || job.generation!=generation ||
      echo->index!=k || echo->generation!=generation || echo->bytes!=stored;
  if (!bad && projected) {
    bad=!body_pack::fixed(k) || stored!=PROJECTION_HEADER+body_pack::RETAINED*state.counts[k] ||
        auth::read32(readback)!=PROJECTION_VERSION || auth::read32(readback+4)!=state.counts[k];
  }
  uint32_t different=bad;
  if (!bad) {
    const body_pack::Layout layout{state.counts[k],job.bytes};
#if TC_CB_TERM_DURABLE_EXEC_SPILL
    auto* saved=state.execution_slot(k);
#endif
    // The disjoint spill slot stays private until the owner sees the result
    // and checks that the original generation is sealed.
    for (uint32_t i=rank;i<job.bytes;i+=width) {
      uint8_t actual;
      if (projected) {
        const int32_t retained=layout.retained(i);
        actual=retained<0 ? layout.expected(i) : readback[PROJECTION_HEADER+retained];
      } else actual=readback[i];
      const uint8_t expected=job.native[i];
      different|=actual^expected;
#if TC_CB_TERM_DURABLE_EXEC_SPILL
      if (saved) saved[i]=expected;
#endif
    }
  }
  if (__syncthreads_or(different) && !threadIdx.x) atomicOr(&job.failed,1u);
}

extern "C" __global__ void tc_term_funded_wait_echo_publish(
    uint32_t k,uint64_t generation,ArchiveWaitEcho* echo) {
  if (blockIdx.x || threadIdx.x || !archive_wait_echo || !k || k>=open_count() || !range_ring::writable(k)) return;
  auto& job=archive_echo_jobs[k];
  const bool valid=job.native && job.generation==generation && !job.failed;
  if (valid) job.checked_at=now_ns();
  if (valid) cuda::atomic_ref<uint64_t,cuda::thread_scope_device>(job.complete)
      .store(generation,cuda::memory_order_release);
  cuda::atomic_ref<uint64_t,cuda::thread_scope_system>(echo->verdict)
      .store(valid ? 1u : 2u,cuda::memory_order_release);
}

TC_FN void consume_wait_echoes() {
  const uint32_t start=state.next_archive;
  const uint32_t end=min(open_count(),start+uint32_t(batch::WIRE_SLOTS));
  bool changed=false;
  for (uint32_t k=start;k<end;++k) {
    if (!k || state.durable_at[k] || !state.archive_posted[k]) continue;
    auto& job=archive_echo_jobs[k];
    const uint64_t complete=cuda::atomic_ref<uint64_t,cuda::thread_scope_device>(job.complete)
        .load(cuda::memory_order_acquire);
    if (complete && job.slot==state.slot[k] &&
        body_ack_candidate(k,complete,job.native,job.bytes) && body_ack_sealed(k,complete)) {
      state.durable_at[k]=now_ns();
#if TC_CB_TERM_ACK_LOOKAHEAD
      publish_lookahead_body(k);
#endif
      changed=true;
    }
  }
  if (changed) body_ack_advance();
}

extern "C" __global__ void tc_term_funded_wait_echo_stamps(uint64_t* out) {
  const uint32_t k=blockIdx.x*blockDim.x+threadIdx.x;
  if (!archive_wait_echo || k>=open_count() || !range_ring::writable(k)) return;
  out[2*k]=archive_echo_jobs[k].started_at;
  out[2*k+1]=archive_echo_jobs[k].checked_at;
}
