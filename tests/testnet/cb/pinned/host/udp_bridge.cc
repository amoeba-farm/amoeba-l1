// The host side of the Amoeba L1 UDP bridge (tensor/release/docs/runtime.md section 3.1):
// moves whole ring records between the GPU's rings
// (kernels/net/wire_abi.h) and UDP sockets.
//
// The CPU is a byte pipe (the CPU rule, tensor/release/docs/overview.md). This file reads a record's own length, lane and sockaddr
// fields and nothing else of a frame: it parses no frame, verifies nothing, reorders nothing,
// drops nothing by content and decides nothing. No protocol timers, no caps: ring sizes are
// allocations. A full inbound ring leaves its socket unread (the OS buffer then drops, like
// Ethernet); a full outbound ring is the GPU's to wait on (it keeps its TX head in place).
// The opt-in bootstrap TCP lane reads a two-byte transport length and binds
// one connection to the configured source tuple. Complete frames enter the
// same inbound ring with their original bytes and the bound source tuple.
//
// TEST-ONLY impairment (compiled with -DTC_BRIDGE_IMPAIR, never in a production build): seeded
// loss, fixed delay + jitter, duplication, reordering and "cut peer X for N ms", applied to whole
// outbound datagrams (a cut also drops inbound datagrams from that peer). Hosts that run in
// containers have no tc netem; this stands in for it.
//
// Host idle (udp_bridge/idle.inc): every thread here polls while its process moved
// anything within the last 10 ms, then sleeps on its sockets and a wake descriptor that any activity in the process
// writes (TC_HOST_IDLE=0: polling always, as before). Thread names: bridge-io, bridge-rx, bridge-tx, bridge-txchild,
// bridge-copy, bridge-peer, bridge-relay, bridge-relayhb.
//
// Receive side (all off unless the environment asks):
// - TC_BRIDGE_RX_STRIPES=S: ring TC_BRIDGE_STRIPE_RING (default 1, the body lane) reads S sockets,
//   each on its own port (tc_bridge_stripe_ports). The sending card chooses the port of every
//   datagram it sends there (round robin in short runs), so the S socket buffers fill evenly and
//   hold S times the kernel's per-socket buffer. All S feed the same inbound ring; stripe 0's port
//   is the ring's ordinary port. (Kernel-side random steering, SO_REUSEPORT with a BPF program,
//   was measured and dropped: a coalesced group of up to 48 datagrams lands on one socket, so the
//   sockets fill unevenly and overflow well below S times one buffer.)
// - TC_BRIDGE_RX_COPIER=1: the receive thread only moves datagrams from sockets into the pinned
//   staging slots; a second thread issues the host-to-device copies. A slow or blocked copy no
//   longer stops the sockets from being drained while staging slots are free.
// - tc_bridge_rx_capacity: how many datagrams of the largest frame a ring's sockets hold, measured
//   at create (the granted buffer and the kernel's charge for one datagram). The card advertises
//   it to the sender in its window credit; the host decides nothing with it.
//
// Mapped receive ring (TC_BRIDGE_RX_MAPPED=1, off unless asked):
// every inbound ring gets a pinned, card-mapped slot ring (rx_ring_abi.h). The receive thread's
// recvmmsg() writes each datagram straight into its slot, the thread writes the 16-byte record
// header, fences and publishes the ring's head once per batch: it calls no CUDA API and copies
// nothing. The card pulls: a small persistent kernel (rx_ingest.cu, launched here at start on its
// own stream) copies each slot once into the device ring the card code already consumes, publishes
// that ring's head and releases the slots. A full slot ring leaves the sockets unread (counted),
// as a full ring always did. TC_BRIDGE_RX_MAPPED=2 (the chosen format): one receive-coalescing
// group of up to 64 KB per slot, split into records on the card; =1: one datagram per slot.
#include <cuda.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/sock_diag.h>
#include <netinet/in.h>
#include <netinet/udp.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../../crates/tensor-gpu/kernels/net/wire_abi.h"
#include "bootstrap_tcp.h"
#include "rx_ring_abi.h"

static_assert(sizeof(tc_wire_record) == TC_WIRE_RECORD_BYTES, "record size");
static_assert(sizeof(tc_wire_peer) == 16, "peer size");
static_assert(sizeof(tc_wire_attach) == 688, "attach size (Python mirror)");
static_assert(sizeof(tc_bridge_config) == 80, "config size (Python mirror)");
static_assert(TC_RX_SLOT_BYTES == TC_WIRE_RECORD_BYTES, "a mapped slot is a device ring record");

namespace {

#include "udp_bridge/bridge_state.inc"

#include "udp_bridge/idle.inc"

#include "udp_bridge/receive.inc"

#include "udp_bridge/send.inc"

#include "udp_bridge/relay.inc"

#include "udp_bridge/transmit_loop.inc"

#include "udp_bridge/setup.inc"

}  // namespace

extern "C" {

#include "udp_bridge/c_api.inc"

}  // extern "C"
