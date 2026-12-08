#pragma once
// Fragment trace (diagnostic, off unless the driver attaches it: TC_TERM_FRAG_TRACE=1).
//
// Follows one body fragment from the leader's card through the wire to a follower's assembly. Every
// event is one 16-byte record in a ring the driver allocates in mapped, pinned host memory
// (tc_term_frag_trace_attach). The bridge library writes the same records for the host side
// (udp_bridge.cc, "fragment trace"); trace_decode.py (tests/testnet/cb/) merges both.
//
// Record (little endian, 16 bytes):
//   u64 ns      %globaltimer (the attach kernel stores one reading so the decoder can align it with
//               the host's CLOCK_REALTIME)
//   u32 body    the body id's first two words folded: range k (id bytes 0..3, low 20 bits) and the
//               arrival width minus one (id bytes 4..7, 12 bits) << 20. With arrival sequencing
//               the id IS (k, width); without it these are the first bytes of a hash.
//   u16 index   fragment index (1,200-byte native fragments), or the event's own field (see below)
//   u8  peers   from << 4 | to (validator ids 0..3; 15 = not known)
//   u8  event   one of the codes below (the host's are 1..31)
//
// Compile it out with -DTC_CB_TERM_FRAG_TRACE=0. Compiled in and not attached, every hook is one
// load of a __device__ bool that is false.
#ifndef TC_CB_TERM_FRAG_TRACE
#define TC_CB_TERM_FRAG_TRACE 1
#endif

#include <stdint.h>
namespace frag_trace {  // the event codes exist either way (call sites name them); the ring only when compiled in
enum Event : uint32_t {
  // Leader card (32..39).
  REWIND = 32,         // a full-body WANT took effect: send cursor of (k, peer) reset; index = cursor before
  WANT_FULL_RX = 33,   // a full-body WANT arrived; index 1 = accepted (cursor will reset), 0 = already pending/ignored
  MASK_RX = 34,        // a selective repair (word mask) arrived: one record per requested fragment
  EXTENT_RX = 35,      // a mixed extent hint (kind 6) was accepted: one record per requested fragment
  EXTENT_IGNORED = 36, // a mixed extent hint was ignored (stale/conflicting/busy); index = word
  REPAIR_SEND = 37,    // the word-repair sender put this fragment on the card's main (repair) ring
  ARCHIVE_WANT = 38,   // a WANT for a range the source ring no longer holds; index 1 = asked of the archive, 0 = no archive serve
  ARCHIVE_SEND = 39,   // the archive sender put this fragment (from the replay slot) on the card's main ring
  // Follower card: one record per fragment received on the body lane (40..55).
  RX_PLACED = 40,      // scalar path: frame_take set the fragment's present bit
  RX_PLACED_RAW = 41,  // raw fast path (core_b_term_funded_receive_fixture): present bit set
  RX_PLACED_MIXED = 42,// mixed native fast path (core_b_mixed_raw_rx_fixture): present bit set
  RX_COMPLETE = 43,    // the body's last fragment: entry W_DONE; index = fragments
  RX_DUP = 44,         // already present (or the entry is not partial any more)
  RX_LATE = 45,        // the range was already verified: dropped
  RX_STALE = 46,       // stale body id (another width / slot / no such range): dropped
  RX_RING_DROP = 47,   // the range's ring slot is not writable: dropped
  RX_REJECT = 48,      // receive_frame refused the record (decode/envelope); index = fragment field
  RX_REJECT_ADDR = 49, // as RX_REJECT, and the record's sender (addr, port) is not the leader's registered one
  RX_DEFERRED = 50,    // the gap reserve deferred it: dropped (the range will be asked again)
  RX_BAD = 51,         // frame_take: malformed fragment
  RX_STORE_FULL = 52,  // frame_take: every wire slot busy or needed: dropped
  RX_EVICT = 53,       // frame_take evicted a partial body to take this slot; body = the evicted body, index = its received count
  RX_BODY_BAD = 54,    // the completed body's header was refused (entry W_EMPTY)
  // Follower card: requests it sent (56..59), one record per requested fragment (full: one record).
  WANT_FULL = 56,      // full-body WANT sent; index = 0xffff
  WANT_MASK = 57,      // selective request (kind 1 or 4) sent: this fragment
  WANT_EXTENT = 58,    // mixed extent hint (kind 6) sent: this fragment
};
}  // namespace frag_trace

#if TC_CB_TERM_FRAG_TRACE
namespace frag_trace {
struct Header {  // the first 64 bytes of the driver's buffer are its own; records follow
  uint64_t magic, records, attach_globaltimer, who;
};
__device__ uint4* ring;
__device__ uint64_t mask;
__device__ unsigned long long head;
__device__ bool on;

__device__ __forceinline__ uint64_t clock_ns() {
  uint64_t ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  return ns;
}
__device__ __forceinline__ uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
// The folded body key of a 32-byte body id (see the record above).
__device__ __forceinline__ uint32_t key(const uint8_t* id) {
  return (le32(id) & 0xfffffu) | ((le32(id + 4) - 1u) & 0xfffu) << 20;
}
__device__ __noinline__ void put_key(uint32_t body, uint32_t index, uint32_t from, uint32_t to, uint32_t event) {
  const unsigned long long at = atomicAdd(&head, 1ull);
  const uint64_t ns = clock_ns();
  uint4 r;
  r.x = uint32_t(ns); r.y = uint32_t(ns >> 32); r.z = body;
  r.w = (index & 0xffffu) | ((from & 15u) << 20) | ((to & 15u) << 16) | (event << 24);
  ring[at & mask] = r;  // one 16-byte store to mapped host memory
}
__device__ __forceinline__ void put(const uint8_t* id, uint32_t index, uint32_t from, uint32_t to, uint32_t event) {
  if (on) put_key(key(id), index, from, to, event);
}
// One record per set bit of `bits` (fragment word w).
__device__ __noinline__ void put_mask(const uint8_t* id, uint32_t w, uint64_t bits, uint32_t from, uint32_t to,
                                      uint32_t event) {
  if (!on) return;
  const uint32_t body = key(id);
  while (bits) {
    put_key(body, w * 64 + __ffsll(bits) - 1, from, to, event);
    bits &= bits - 1;
  }
}
}  // namespace frag_trace

// The driver's mapped buffer (Header, then 2^log2 records); log2 0 detaches.
extern "C" __global__ void tc_term_frag_trace_attach(uint64_t* buffer, uint32_t log2, uint32_t who) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace frag_trace;
  if (!log2 || log2 > 30 || !buffer) { on = false; __threadfence_system(); return; }
  auto* h = reinterpret_cast<volatile Header*>(buffer);
  h->magic = 0x31544152544746ull;  // "FGTRAT1"
  h->records = 1ull << log2;
  h->who = who;
  ring = reinterpret_cast<uint4*>(buffer + 8);
  mask = (1ull << log2) - 1;
  head = 0;
  h->attach_globaltimer = clock_ns();
  __threadfence_system();
  on = true;
}
extern "C" __global__ void tc_term_frag_trace_head(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = frag_trace::head; out[1] = frag_trace::on; out[2] = frag_trace::clock_ns();
}
#define FRAG_TRACE(...) ::frag_trace::put(__VA_ARGS__)
#define FRAG_TRACE_KEY(body, ...) do { if (::frag_trace::on) ::frag_trace::put_key(body, __VA_ARGS__); } while (0)
#define FRAG_TRACE_MASK(...) ::frag_trace::put_mask(__VA_ARGS__)
#else
#define FRAG_TRACE(...) ((void)0)
#define FRAG_TRACE_KEY(...) ((void)0)
#define FRAG_TRACE_MASK(...) ((void)0)
#endif
