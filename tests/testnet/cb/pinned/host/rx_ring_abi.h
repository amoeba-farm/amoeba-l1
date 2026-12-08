/* Mapped receive ring (TC_BRIDGE_RX_MAPPED, not in production): the layout shared
 * by the host producer (udp_bridge.cc) and the card's ingest kernel (rx_ingest.cu).
 *
 * One ring per inbound lane, two allocations:
 *   data ring: `slot_count` (a power of two) fixed-size slots in pinned host memory mapped into the
 *     card's address space (write-combined unless the bridge was asked otherwise). Two formats:
 *     - groups (format 2, the default): a slot of TC_RX_GROUP_SLOT_BYTES holds one receive
 *       coalescing (GRO) group as recvmmsg() wrote it, up to 64 KB of equal-size datagrams back to
 *       back (one datagram when the kernel did not coalesce), after a 64-byte header the producer
 *       writes: [0] group bytes (0 = nothing to deliver, e.g. truncated), [1] segment size | lane
 *       << 32, [2] source address | port << 32. The card splits a group into device records.
 *     - slots (format 1): a slot of TC_RX_SLOT_BYTES holds one datagram exactly as tc_wire_record
 *       lays it out: a 16-byte header the producer writes (length, lane, source address and port;
 *       length 0 = nothing to deliver) and the frame bytes, which recvmmsg() wrote there directly.
 *   control block (tc_rx_ctrl): ordinary (not write-combined) mapped pinned memory. `head` is
 *     written by the producer only and read by the card; `tail` by the card only and read by the
 *     producer. They sit on separate 64-byte lines, and the card's diagnostics on lines of their own.
 *
 * Ordering (single producer, single consumer):
 *   producer: payload and header of slots [head, head+n) written; SFENCE (drains write-combining
 *     buffers: an ordinary store to `head` could otherwise become visible before them); then
 *     store head += n. It never writes a slot at or beyond tail + slot_count.
 *   card: load head; fence; read each slot of [tail, head) once (L1/L2-bypassing loads) into the
 *     device ring; device fence; publish the device ring's head; system fence; store tail.
 * Every size here is an allocation, never a protocol limit. The host reads no frame byte. */
#ifndef TC_RX_RING_ABI_H
#define TC_RX_RING_ABI_H
#include <stdint.h>

#define TC_RX_SLOT_BYTES 1536u      /* format 1: == TC_WIRE_RECORD_BYTES, a slot is a device ring record */
#define TC_RX_HEADER_BYTES 16u
#define TC_RX_GROUP_HEADER 64u      /* format 2: header, then the group's bytes */
#define TC_RX_GROUP_BYTES 65536u    /* the largest coalesced group (a UDP payload is at most 65,507) */
#define TC_RX_GROUP_SLOT_BYTES (TC_RX_GROUP_HEADER + TC_RX_GROUP_BYTES)
#define TC_RX_GROUP_BATCH 8u        /* groups per card batch: the device staging holds this many */
#define TC_RX_RINGS_MAX 4u          /* rings one ingest kernel serves (a bridge has 1..3) */
#define TC_RX_HIST 16u

/* The card's diagnostics for one ring (written by the ingest kernel, read by the host between runs). */
typedef struct tc_rx_diag {
  uint64_t batches;        /* published batches */
  uint64_t slots;          /* host slots released */
  uint64_t records;        /* device records published */
  uint64_t bytes;          /* frame bytes moved */
  uint64_t empty;          /* slots with length 0 (nothing delivered) */
  uint64_t device_full;    /* polls that found host slots but no room in the device ring */
  uint64_t device_full_max_ns;  /* longest wait for room in the device ring */
  uint64_t gap_max_ns;     /* longest time between two polls of this ring's head */
  uint64_t batch_max_ns;   /* longest batch: head seen -> device cursor published */
  uint64_t batch_max_at;   /* card global timer when it began */
  uint64_t batch_max_slots;
  uint64_t polls;
  uint64_t started_ns, stopped_ns;  /* card global timer */
  uint64_t pad[2];
  uint64_t hist[TC_RX_HIST];  /* batch durations, bucket b: under 128 << b ns */
} tc_rx_diag;

typedef struct tc_rx_ctrl {
  volatile uint64_t head;      /* producer: slots published */
  uint64_t produced_ns;        /* producer: CLOCK_MONOTONIC of the last publish (diagnostic) */
  uint64_t pad0[6];
  volatile uint64_t tail;      /* card: slots released (read) */
  volatile uint64_t published; /* card: device ring head (records) */
  uint64_t pad1[6];
  volatile uint64_t stop;      /* host: 1 = the ingest kernel returns */
  volatile uint64_t running;   /* card: 1 while the kernel runs */
  uint64_t pad2[6];
  uint64_t pad3[8];
  tc_rx_diag diag;             /* card */
} tc_rx_ctrl;

/* One ring as the ingest kernel sees it (device addresses). */
typedef struct tc_rx_ring_desc {
  uint64_t slots;       /* mapped data ring (device address of the host allocation) */
  uint64_t ctrl;        /* mapped tc_rx_ctrl */
  uint64_t d_records;   /* device ring (VRAM), what the existing card code consumes */
  uint64_t d_head;      /* device ring head (VRAM) */
  uint64_t d_tail;      /* device ring tail (VRAM in this mode), stored by the existing consumers */
  uint64_t slot_count;  /* power of two */
  uint64_t d_capacity;  /* power of two */
  uint64_t staging;     /* format 2: VRAM, TC_RX_GROUP_BATCH groups of TC_RX_GROUP_SLOT_BYTES */
  uint32_t format;      /* 1 slots, 2 groups */
  uint32_t slot_bytes;
  uint64_t pad;
} tc_rx_ring_desc;

#ifdef __cplusplus
static_assert(sizeof(tc_rx_diag) == 32 * 8, "diag layout");
static_assert(sizeof(tc_rx_ring_desc) == 80, "desc layout");
#endif
#endif /* TC_RX_RING_ABI_H */
