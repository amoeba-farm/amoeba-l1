#pragma once
#if defined(TC_GPUNETIO) && !TC_GPUNETIO
#error "TC_GPUNETIO=0 builds without NVIDIA DOCA: nothing in it may include net/gpunetio.cuh"
#endif
// Actual, unmodified NVIDIA DOCA 3.5.0098 device functions. The build verifies
// pinned headers; no substitute functions bearing NVIDIA's names live here.
#include <doca_gpunetio_dev_eth_txq.cuh>
#include <doca_gpunetio_dev_eth_rxq.cuh>
#include "packet.cuh"

namespace tc::net {
constexpr uint32_t MAX_SLOTS = 64; // Simulator allocation, never a market rule.
constexpr auto EXCLUSIVE = DOCA_GPUNETIO_ETH_RESOURCE_SHARING_MODE_EXCLUSIVE;
constexpr auto GPU_SCOPE = DOCA_GPUNETIO_ETH_SYNC_SCOPE_GPU;
constexpr auto SM_DB = DOCA_GPUNETIO_ETH_NIC_HANDLER_GPU_SM_DB;

template<typename P, uint32_t Slots = MAX_SLOTS> struct PacketTxQueue {
  static_assert(Slots && !(Slots & (Slots - 1)) && Slots <= MAX_SLOTS, "fixture queue allocation");
  doca_gpu_eth_txq sdk;
  alignas(64) doca_gpu_dev_eth_txq_wqe wqes[Slots];
  alignas(64) mlx5_cqe64 cqes[Slots];
  P packets[Slots];
  alignas(8) uint64_t doorbell;
  uint32_t dbr, cq_dbr;
  // Virtual NIC state. Application code never uses these to release a TX slot.
  uint64_t visible, fetched, completed, due[Slots];
  uint32_t qpn, key;
};
template<typename P, uint32_t Slots = MAX_SLOTS> struct PacketRxQueue {
  static_assert(Slots && !(Slots & (Slots - 1)) && Slots <= MAX_SLOTS, "fixture queue allocation");
  doca_gpu_eth_rxq sdk;
  alignas(64) mlx5_cqe64 cqes[Slots];
  P packets[Slots];
  uint32_t dbr, cq_dbr;
  uint64_t produced, credits, generations[Slots], starvation, overwrites;
  // Instrumentation only: a real NIC does not supply these generation counters.
  uint64_t copied;
};
using TxQueue = PacketTxQueue<Packet>;
using RxQueue = PacketRxQueue<Packet>;
struct Batch {
  uint64_t first, generation;
  uint32_t count;
  doca_gpu_dev_eth_rxq_attr attrs[MAX_SLOTS];
};

template<typename P, uint32_t Slots>
TC_FN void init_tx(PacketTxQueue<P, Slots>& t, uint32_t cap, uint32_t qpn) {
  t = {};
  auto& q = t.sdk;
  t.qpn = qpn; t.key = 0xa6000000u | qpn;
  q.wqe_addr = (uintptr_t)t.wqes; q.wqe_db = (uintptr_t)&t.doorbell;
  q.wqe_db_rec = (uintptr_t)&t.dbr; q.wqe_mask = cap - 1;
  q.cqe_addr = (uintptr_t)t.cqes; q.cq_db_rec = (uintptr_t)&t.cq_dbr;
  q.cqe_num = cap; q.cqe_mask = cap - 1;
  q.sq_num_shift8 = qpn << 8;
  q.sq_num_shift8_be = doca_gpu_dev_eth_bswap32(qpn << 8);
  q.sq_num_shift8_be_1ds = doca_gpu_dev_eth_bswap32((qpn << 8) | 3);
  q.const_cflags_always_be = doca_gpu_dev_eth_bswap32(MLX5_WQE_CTRL_CQ_UPDATE);
  q.nic_handler = SM_DB;
  for (uint32_t i = 0; i < cap; ++i) t.cqes[i].op_own = MLX5_CQE_INVALID << 4;
}
template<typename P, uint32_t Slots>
TC_FN void init_rx(PacketRxQueue<P, Slots>& r, uint32_t cap) {
  r = {};
  auto& q = r.sdk;
  q.pkt_addr = (uintptr_t)r.packets; q.pkt_num = cap; q.max_pkt_sz = sizeof(P);
  q.wqe_num = cap; q.wqe_mask = cap - 1; q.wqe_pi = cap;
  q.wqe_db_rec = (uintptr_t)&r.dbr;
  q.cqe_addr = (uintptr_t)r.cqes; q.cq_db_rec = (uintptr_t)&r.cq_dbr;
  q.cqe_num = cap; q.cqe_mask = cap - 1;
  // All writes here originate on this GPU, not an external PCIe DMA engine.
  // Disabling MCST is valid for this simulator only; it does NOT validate
  // pre-Hopper NIC visibility. Physical setup must enable the SDK's MCST path.
  q.need_mcst = false;
  r.credits = cap;
  doca_gpu_dev_eth_rxq_submit_dbr(&q, cap);
  for (uint32_t i = 0; i < cap; ++i) r.cqes[i].op_own = MLX5_CQE_INVALID << 4;
}
template<typename P, uint32_t Slots>
TC_FN bool tx_space(const PacketTxQueue<P, Slots>& t) {
  return t.sdk.sq_rsvd_index - t.sdk.cqe_ci < uint64_t(t.sdk.wqe_mask) + 1;
}
template<typename P, uint32_t Slots>
TC_FN bool post(PacketTxQueue<P, Slots>& t, const P& p, uint32_t len) {
  if (len > sizeof(p.bytes) || !tx_space(t)) return false;
  auto idx = doca_gpu_dev_eth_txq_reserve_wq_slots<EXCLUSIVE>(&t.sdk, 1);
  auto slot = idx & t.sdk.wqe_mask;
#if TC_S5C_WIDE_COPY
  wide_copy(t.packets[slot].bytes, p.bytes, len);
#else
  for (uint32_t i = 0; i < len; ++i) t.packets[slot].bytes[i] = p.bytes[i];
#endif
  auto* wqe = doca_gpu_dev_eth_txq_get_wqe_ptr(&t.sdk, idx);
  doca_gpu_dev_eth_txq_wqe_prepare_send(&t.sdk, wqe, idx, (uintptr_t)&t.packets[slot],
      doca_gpu_dev_eth_bswap32(t.key), len, DOCA_GPUNETIO_ETH_SEND_FLAG_NOTIFY);
  doca_gpu_dev_eth_txq_mark_wqes_ready<EXCLUSIVE>(&t.sdk, idx, idx);
  return true;
}
template<typename P, uint32_t Slots>
TC_FN void submit(PacketTxQueue<P, Slots>& t) {
  doca_gpu_dev_eth_txq_submit<EXCLUSIVE, GPU_SCOPE, SM_DB>(&t.sdk, t.sdk.sq_ready_index);
}
template<typename P, uint32_t Slots>
TC_FN bool poll(PacketTxQueue<P, Slots>& t) {
  while (t.sdk.cqe_ci < t.sdk.sq_rsvd_index) {
    auto before = t.sdk.cqe_ci;
    auto status = doca_gpu_dev_eth_txq_poll_completion_at<EXCLUSIVE, GPU_SCOPE>(
        &t.sdk, before, DOCA_GPUNETIO_ETH_WAIT_FLAG_NB);
    if (status != DOCA_SUCCESS) return false;
    // NB reports success even without a completion. Only advancing CQ ownership
    // releases a source buffer. Never reserve/skip a missing CQ slot.
    if (t.sdk.cqe_ci == before) break;
  }
  return true;
}
template<typename P, uint32_t Slots>
TC_FN bool cqe_ready(const PacketRxQueue<P, Slots>& r, uint64_t idx) {
  auto op = doca_gpu_dev_eth_load_relaxed_sys_global((uint8_t*)&r.cqes[idx & r.sdk.cqe_mask].op_own);
  return (op >> 4) != MLX5_CQE_INVALID && (op & 1) == !!(idx & r.sdk.cqe_num);
}
template<typename P, uint32_t Slots>
TC_FN bool receive(PacketRxQueue<P, Slots>& r, uint32_t max, Batch& batch) {
  batch = {};
  if (max > Slots) return false;
  uint32_t available = 0;
  while (available < max && cqe_ready(r, r.sdk.cqe_ci + available)) ++available;
  if (!available) return true;
  batch.generation = r.sdk.cqe_ci;
  // Call with a known ready count: the SDK's zero-timeout receive otherwise
  // waits indefinitely for max_rx_pkts. No CPU polling or per-packet launches.
  return doca_gpu_dev_eth_rxq_recv<DOCA_GPUNETIO_ETH_EXEC_SCOPE_THREAD,
      DOCA_GPUNETIO_ETH_MCST_DISABLED, SM_DB, DOCA_GPUNETIO_ETH_RX_ATTR_ALL>(
      &r.sdk, available, 0, &batch.first, &batch.count, batch.attrs) == DOCA_SUCCESS;
}
template<typename P, uint32_t Slots>
TC_FN bool copy_received(PacketRxQueue<P, Slots>& r, const Batch& b, uint32_t i, P& p) {
  if (b.count > Slots || i >= b.count || b.attrs[i].bytes > sizeof(p.bytes)) return false;
  auto slot = (b.first + i) & r.sdk.wqe_mask;
  if (r.generations[slot] != b.generation + i + 1) return false;
  const auto* src = (const P*)doca_gpu_dev_eth_rxq_get_pkt_addr(&r.sdk, b.first + i);
#if defined(TC_LANE_RX_COPY) && TC_LANE_RX_COPY && TC_S5C_WIDE_COPY
  // The frame copied a word at a time (wide_copy, the same bytes).
  wide_copy(p.bytes, src->bytes, b.attrs[i].bytes);
#else
  for (uint32_t j = 0; j < b.attrs[i].bytes; ++j) p.bytes[j] = src->bytes[j];
#endif
  r.copied = b.generation + i + 1;
  return true;
}
} // namespace tc::net
