// The execution grid opens this lease only while it computes a newer private
// range. During that interval the checked prefix and older result slots are
// stable. The narrow verifier never touches the active financial state.
namespace fast_private_commit {
enum Window : uint32_t { CLOSED, AVAILABLE, OWNED, CLOSING };
struct State {
  uint32_t mode, window;
  uint64_t attempts, claimed, checked, published, checked_sequence, max_hold_ns;
  term_wire::ProofFrame<N> proof;
  TermVerifyBlock<N> verify;
  TermExecutionPath path;
};
__device__ State state;

TC_FN void open() {
  if (state.mode) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(state.window)
        .store(AVAILABLE, cuda::memory_order_release);
  }
}

TC_FN void close() {
  if (!state.mode) return;
  auto lease = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(state.window);
  if (lease.exchange(CLOSING, cuda::memory_order_acq_rel) != OWNED) {
    lease.store(CLOSED, cuda::memory_order_release);
    return;
  }
  // A lease is claimed by an already-running CTA. It reads immutable inputs
  // and verifies a bounded proof without waiting on the execution grid.
  while (lease.load(cuda::memory_order_acquire) != CLOSED)
    __nanosleep(128);
}

TC_FN void release() {
  auto lease = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(state.window);
  uint32_t expected = OWNED;
  if (!lease.compare_exchange_strong(expected, AVAILABLE, cuda::memory_order_acq_rel))
    lease.store(CLOSED, cuda::memory_order_release);
}

TC_FN bool ready(mb::Item& item) {
  if (atomicAdd(&item.phase, 0u) != mb::READY) return false;
  __threadfence();
  return next_item(item, mb::READY) && item.sequence != state.checked_sequence &&
      item.range_count && item.range_count <= mb::RANGES &&
      item.wire_size <= sizeof(item.proof) && term_same_anchor(item.prior, local.applied) &&
      local.private_rows >= local.rows && item.range_count <= local.private_rows - local.rows;
}
}  // namespace fast_private_commit
