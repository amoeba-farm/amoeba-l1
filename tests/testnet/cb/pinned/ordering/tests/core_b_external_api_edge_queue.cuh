#pragma once
// Include inside api_source. One receive producer and one reply owner.
namespace edge {
struct Refusal { uint64_t cookie; uint8_t request[32]; };
constexpr uint32_t OUTBOX_CAPACITY = 1024;
using Counter = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;
__device__ bool active, blocked;
__device__ Refusal outbox[OUTBOX_CAPACITY];
__device__ unsigned long long head, tail;
__device__ unsigned long long offered, rejected, final_end, final_ranges;
__device__ unsigned long long held;
__device__ uint64_t potential_grants;
constexpr uint32_t BASE_WAVE_FRAMES = 64;
#if TC_CB_EDGE_STRIPED_CRYPTO
constexpr uint32_t WAVE_FRAMES = 512;
__device__ uint32_t frame_budget = WAVE_FRAMES;
#else
constexpr uint32_t WAVE_FRAMES = BASE_WAVE_FRAMES;
#endif
__device__ uint64_t wave_first;
__device__ uint32_t wave_count;
__device__ bool wave_owned;

#if TC_CB_EDGE_RELIABLE_DENIAL
__device__ bool reliable;
__device__ uint32_t test_drop;
__device__ unsigned long long retired, retries, acked, dropped, ack_bad;
__device__ unsigned long long delivery_state[OUTBOX_CAPACITY];
__device__ uint64_t retry_at, retry_cursor;
constexpr unsigned READY=0, READING=1, ACKED=2;

TC_FN unsigned long long token(uint64_t slot, unsigned state) { return (slot + 1) * 4 + state; }

TC_FN bool acknowledge(uint64_t sequence, const Refusal& ack) {
  if (!reliable || !sequence || sequence >= (1ull << 62)) return false;
  const auto slot = sequence - 1;
  const auto low = Counter(retired).load(cuda::memory_order_acquire);
  const auto high = Counter(tail).load(cuda::memory_order_acquire);
  if (slot < low || slot >= high) return false;
  auto status = Counter(delivery_state[slot % OUTBOX_CAPACITY]);
  auto expected = token(slot, READY);
  if (!status.compare_exchange_strong(expected, token(slot, READING), cuda::memory_order_acquire))
    return expected == token(slot, ACKED);
  // The transmit owner cannot retire a READING slot, so each full-byte
  // identity stays immutable all the way through acknowledgment.
  const auto& saved = outbox[slot % OUTBOX_CAPACITY];
  const bool exact = saved.cookie == ack.cookie && auth::equal(saved.request, ack.request, 32);
  status.store(token(slot, exact ? ACKED : READY), cuda::memory_order_release);
  if (exact) Counter(acked).fetch_add(1, cuda::memory_order_relaxed);
  return exact;
}

TC_FN void retire_acknowledged() {
  auto next = Counter(retired).load(cuda::memory_order_relaxed);
  const auto end = Counter(tail).load(cuda::memory_order_relaxed);
  while (next < end &&
         Counter(delivery_state[next % OUTBOX_CAPACITY]).load(cuda::memory_order_acquire) == token(next, ACKED))
    ++next;
  Counter(retired).store(next, cuda::memory_order_release);
}
#endif

TC_FN bool enabled() { return active; }
TC_FN bool peek(Refusal& refusal) {
  const auto next = Counter(tail).load(cuda::memory_order_relaxed);
  if (next == Counter(head).load(cuda::memory_order_acquire)) return false;
  refusal = outbox[next % OUTBOX_CAPACITY];
  return true;
}
TC_FN void pop() {
  // Only the reply owner calls this, after publishing the exact peeked row.
  Counter(tail).fetch_add(1, cuda::memory_order_release);
}
TC_FN uint32_t room_available() {
  const auto low = Counter(
#if TC_CB_EDGE_RELIABLE_DENIAL
      reliable ? retired : tail
#else
      tail
#endif
      ).load(cuda::memory_order_acquire);
  const auto used = Counter(head).load(cuda::memory_order_relaxed) - low;
  return used < OUTBOX_CAPACITY ? uint32_t(OUTBOX_CAPACITY - used) : 0u;
}
TC_FN bool room(uint32_t count) {
  return count <= room_available();
}
TC_FN void write_refusal(uint64_t slot, uint64_t cookie, const uint8_t* request, uint32_t bytes) {
  Sha256 hash;
  sha_init(&hash);
  sha_update(&hash, request, bytes);
  auto& refusal = outbox[slot % OUTBOX_CAPACITY];
  refusal.cookie = cookie;
  sha_final(&hash, refusal.request);
#if TC_CB_EDGE_RELIABLE_DENIAL
  if (reliable)
    Counter(delivery_state[slot % OUTBOX_CAPACITY]).store(token(slot, READY), cuda::memory_order_release);
#endif
}
TC_FN void push(uint64_t cookie, const uint8_t* request, uint32_t bytes) {
  const auto next = Counter(head).load(cuda::memory_order_relaxed);
  write_refusal(next, cookie, request, bytes);
  Counter(head).store(next + 1, cuda::memory_order_release);
}
// open_end: configured over an open end (arrival::OPEN_END). A finite run's
// arrival::end_position counts offered requests (denials included) and stops intake there; an open term has
// no such count. Its end comes later as a stream position (tc_term_arrival_end, cut by truncate_at), and
// once the cursor reaches it nothing more is taken (0 here: every "offered >= end" check stops).
__device__ bool open_end;
TC_FN uint64_t offered_end() {
  if (!open_end) return arrival::end_position;
  const uint64_t end = *reinterpret_cast<volatile const uint64_t*>(&arrival::end_position);
  return end == arrival::OPEN_END || arrival::cursor.position < end ? UINT64_MAX : 0;
}
TC_FN bool input_complete() {
  return active && Counter(final_ranges).load(cuda::memory_order_acquire) != 0;
}
TC_FN bool drained() {
  return !active || (input_complete() &&
      Counter(head).load(cuda::memory_order_acquire) == Counter(tail).load(cuda::memory_order_acquire));
}
}
