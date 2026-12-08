#pragma once
// The production build without NVIDIA DOCA GPUNetIO (-DTC_GPUNETIO=0; protocol/peer_transport.cuh includes this
// file in place of gpunetio.cuh). Production moves its packets through the host UDP bridge (net/wire.cuh) and
// never posts to or reads a GPUNetIO queue: the ordering module has its own endpoints on the bridge's rings, and
// the sink's actor (LiveActor, TC_CB_100K_SCALE) has no transport endpoint.
//
// These declarations only let the transport templates (peer_transport.cuh, batch_wire.cuh, core_b_catchup.cuh)
// parse without the SDK's headers. There is no queue here, and no stand-in for NVIDIA's functions: each function
// below stops the build (static_assert) if code that calls it is ever compiled in. A build that needs the queues
// (the GPUNetIO simulator and its tests) compiles with the DOCA headers, as before (TC_GPUNETIO unset or 1).
#include "packet.cuh"

namespace tc::net {
template<typename P> inline constexpr bool gpunetio_compiled_out = false;
constexpr uint32_t MAX_SLOTS = 64;
// Shapes only. A member type the compiler must lay out when the transport templates are read; nothing fills them.
template<typename P, uint32_t Slots = MAX_SLOTS> struct PacketTxQueue {};
template<typename P, uint32_t Slots = MAX_SLOTS> struct PacketRxQueue {};
struct ReceivedAttr { uint32_t bytes; };
struct Batch {
  uint64_t first, generation;
  uint32_t count;
  ReceivedAttr attrs[MAX_SLOTS];
};

#define TC_NO_GPUNETIO_STOP(P) \
  static_assert(gpunetio_compiled_out<P>, "GPUNetIO queues are compiled out (TC_GPUNETIO=0): this code needs the DOCA build")
template<typename P, uint32_t Slots>
TC_FN void init_tx(PacketTxQueue<P, Slots>&, uint32_t, uint32_t) { TC_NO_GPUNETIO_STOP(P); }
template<typename P, uint32_t Slots>
TC_FN void init_rx(PacketRxQueue<P, Slots>&, uint32_t) { TC_NO_GPUNETIO_STOP(P); }
template<typename P, uint32_t Slots>
TC_FN bool tx_space(const PacketTxQueue<P, Slots>&) { TC_NO_GPUNETIO_STOP(P); return false; }
template<typename P, uint32_t Slots>
TC_FN bool post(PacketTxQueue<P, Slots>&, const P&, uint32_t) { TC_NO_GPUNETIO_STOP(P); return false; }
template<typename P, uint32_t Slots>
TC_FN void submit(PacketTxQueue<P, Slots>&) { TC_NO_GPUNETIO_STOP(P); }
template<typename P, uint32_t Slots>
TC_FN bool poll(PacketTxQueue<P, Slots>&) { TC_NO_GPUNETIO_STOP(P); return false; }
template<typename P, uint32_t Slots>
TC_FN bool receive(PacketRxQueue<P, Slots>&, uint32_t, Batch&) { TC_NO_GPUNETIO_STOP(P); return false; }
template<typename P, uint32_t Slots>
TC_FN bool copy_received(PacketRxQueue<P, Slots>&, const Batch&, uint32_t, P&) { TC_NO_GPUNETIO_STOP(P); return false; }
#undef TC_NO_GPUNETIO_STOP
} // namespace tc::net
