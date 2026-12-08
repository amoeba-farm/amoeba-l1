/* The UDP bridge's ring layout: one plain C definition included by the device
 * (net/wire.cuh, under -DTC_BRIDGE) and by the host bridge
 * (tensor/tests/bridge/udp_bridge.cc, the runner's Python mirror). Design and
 * rules: docs/runtime.md. Every size here is an
 * ALLOCATION (how much memory a ring holds), never a protocol limit.
 *
 * The CPU is a byte pipe: it moves whole records between these rings and UDP
 * sockets. It parses no frame, checks nothing and chooses nothing; the GPU
 * decides which frames leave, where they go, and what it accepts. */
#ifndef TC_WIRE_ABI_H
#define TC_WIRE_ABI_H
#include <stdint.h>

#define TC_WIRE_ABI_VERSION 1u
/* One ring slot: a 16-byte header and the frame's bytes. A frame is at most
 * 42 + 64 + 1,200 = 1,306 bytes (protocol/fragments.cuh); 1,520 is room. */
#define TC_WIRE_RECORD_BYTES 1536u
#define TC_WIRE_FRAME_MAX (TC_WIRE_RECORD_BYTES - 16u)
/* Lane 0: the links (validators' and the client's); lane 1: the checkpoint links. */
#define TC_WIRE_LANES 2u
/* Inbound rings the attach block can describe (an allocation of the block). */
#define TC_WIRE_IN_RINGS_MAX 16u
/* Peer table entries: identities 0..N-1 the validators, N the client (N = 4). */
#define TC_WIRE_PEERS 8u
/* tc_wire_peer.flags */
#define TC_WIRE_PEER_PRESENT 1u  /* this identity has an address (routable; allowlisted as a source) */

/* One ring slot. Outbound (GPU -> host): addr/port are the DESTINATION the GPU
 * chose from its peer table. Inbound (host -> GPU): addr/port are the datagram's
 * SOURCE as recvmmsg reported it; the host writes them and checks nothing.
 * addr and port hold sockaddr_in's bytes as they are (network byte order):
 * addr = sin_addr.s_addr, port = sin_port. */
typedef struct tc_wire_record {
  uint32_t length;   /* frame bytes in `bytes` (1..TC_WIRE_FRAME_MAX) */
  uint16_t lane;     /* 0 or 1. Inbound ring r's records carry lane r % 2 (rings 0 and 1: lanes 0 and 1;
                        more rings, e.g. one per sender class, alternate); the device takes the lane from
                        the record, never from the ring's number. */
  uint16_t pad0;     /* 0 */
  uint32_t addr;     /* IPv4, network order */
  uint16_t port;     /* UDP port, network order */
  uint16_t pad1;     /* 0 */
  uint8_t bytes[TC_WIRE_FRAME_MAX];  /* the frame byte for byte, virtual Ethernet/IPv4/UDP header included */
} tc_wire_record;

/* Where identity v is reached, and what it must send from. port[l]: the
 * destination port for lane l. src_port[l]: the source port its datagrams on
 * lane l must carry; 0 = any (a peer behind NAT that rewrites ports: only the
 * address is then compared). */
typedef struct tc_wire_peer {
  uint32_t addr;         /* IPv4, network order */
  uint16_t port[2];      /* network order */
  uint16_t src_port[2];  /* network order; 0: not compared */
  uint32_t flags;        /* TC_WIRE_PEER_PRESENT */
} tc_wire_peer;

/* The attach block: written by the host into device memory and passed to
 * tc_runtime_wire_attach, which copies it into the Runtime. Addresses are
 * device addresses (CUdeviceptr) of memory the bridge allocated.
 *
 * Outbound ring (one): out_records[out_capacity] slots, out_head (records the
 * GPU has written; the GPU stores it, the host reads it), out_tail (records the
 * host has sent; the host stores it, the GPU reads it). out_records and
 * out_head are either mapped pinned host memory (cuMemHostAlloc DEVICEMAP) or
 * VRAM the host pulls with async D2H copies; out_tail is mapped pinned memory.
 *
 * Inbound rings (in_rings of them, one per local socket): in_records[r] slots
 * and in_head[r] in VRAM, written by the host with cuMemcpyHtoDAsync on a
 * NON-BLOCKING stream, the records first and the head word after them in the
 * same stream; in_tail[r] (records the GPU has taken) in mapped pinned memory,
 * stored by the GPU. Capacities are powers of two. */
typedef struct tc_wire_attach {
  uint32_t version;     /* TC_WIRE_ABI_VERSION */
  uint32_t hosted;      /* bit v: validator v hosted here; bit N: the client */
  uint32_t in_rings;    /* 1..TC_WIRE_IN_RINGS_MAX */
  uint32_t flags;       /* 0 */
  uint64_t out_capacity;
  uint64_t out_records, out_head, out_tail;
  uint64_t in_capacity[TC_WIRE_IN_RINGS_MAX];
  uint64_t in_records[TC_WIRE_IN_RINGS_MAX];
  uint64_t in_head[TC_WIRE_IN_RINGS_MAX];
  uint64_t in_tail[TC_WIRE_IN_RINGS_MAX];
  tc_wire_peer peers[TC_WIRE_PEERS];
} tc_wire_attach;

/* tc_runtime_wire_status, out[] words (the device's counters, read between leases). */
enum {
  TC_WS_HOSTED = 0, TC_WS_ON, TC_WS_OUT_LINK, TC_WS_OUT_CHECKPOINT, TC_WS_OUT_FULL, TC_WS_OUT_NO_ROUTE,
  TC_WS_IN_MOVED, TC_WS_IN_WAITS, TC_WS_IN_LOST, TC_WS_SRC_MISMATCH, TC_WS_IN_MALFORMED, TC_WS_IN_UNROUTABLE,
  TC_WS_OUT_PRODUCED, TC_WS_OUT_TAIL_SEEN, TC_WS_IN_RINGS, TC_WS_RESERVATIONS,
  TC_WS_TAKEN = 16,                       /* 16 words: records taken from inbound ring r */
  TC_WS_WORDS = 16 + TC_WIRE_IN_RINGS_MAX
};

#ifndef __CUDACC__
/* The host bridge library's entry points (tensor/tests/bridge/udp_bridge.cc).
 * create: allocate the rings in the CUDA context `cu_context` (current on the
 * calling thread), open one UDP socket per inbound ring, and fill the ring
 * fields of *attach (the caller fills hosted and peers, uploads it and runs
 * tc_runtime_wire_attach). start: its thread runs (pinned to `cpu` unless -1),
 * busy-polling. Ring sizes are allocations. */
typedef struct tc_bridge_config {
  uint32_t version;          /* TC_WIRE_ABI_VERSION */
  uint32_t in_rings;         /* sockets = inbound rings; ring r's socket sends lane r's frames when r < 2 */
  uint32_t bind_addr;        /* network order; 0: INADDR_ANY */
  uint32_t out_mode;         /* 0: mapped pinned outbound ring; 1: VRAM ring pulled by async D2H */
  uint16_t port[TC_WIRE_IN_RINGS_MAX];  /* local UDP port of socket r, host order */
  uint64_t out_capacity, in_capacity;   /* records, powers of two */
  void* cu_context;          /* CUcontext */
  int32_t cpu;               /* core for the thread; -1: not pinned */
  uint32_t pad;
} tc_bridge_config;
#ifdef __cplusplus
extern "C" {
#endif
void* tc_bridge_create(const tc_bridge_config* config, tc_wire_attach* attach);
int tc_bridge_start(void* bridge);
int tc_bridge_stop(void* bridge);
/* Host counters: datagrams sent, received, send errors, oversize datagrams
 * dropped, records copied in, bytes out, bytes in, inbound-full stops (a socket
 * left unread while its ring was full), then by ring: records in. 32 words. */
void tc_bridge_counters(void* bridge, uint64_t* out);
void tc_bridge_destroy(void* bridge);
#ifdef __cplusplus
}
#endif
#endif /* __CUDACC__ */
#endif /* TC_WIRE_ABI_H */
