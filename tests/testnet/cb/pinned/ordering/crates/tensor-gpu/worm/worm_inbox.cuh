// The leader's inbox of worm sections that arrived on followers' votes (TC_WORM_GUARD slice 4; ordering only).
// The vote handler (core_b_term_stream_fixture.cuh dispatch_frame) pushes; the holder of the placement lease drains
// (core_b_external_api_receive.cuh worm_vote::drain). Included after worm.cuh, at file scope.
#pragma once
#include <cuda/atomic>
namespace tc::worm::inbox {
TC_FN uint64_t clock_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
constexpr uint32_t INBOX = 32, ROW_MAX = 1024;
__device__ uint8_t rows[INBOX][ROW_MAX];
__device__ uint32_t lengths[INBOX];
__device__ uint32_t head, tail;           // head: next to drain; tail: next free (push under the vote handler)
__device__ uint64_t received, duplicates, dropped, drained, last_seq[::tc::worm::SLOTS];
__device__ uint64_t received_ns[INBOX], card_ns[INBOX], first_ns, place_wait_ns_sum, place_wait_ns_max;
// Quote age (one card: the follower's card time is this card's globaltimer): from the view read the section was
// computed on (its card_time) to its arrival here, and to its placement in the stream. Sums, maxima, counts.
__device__ uint64_t age_receive_sum, age_receive_max, age_place_sum, age_place_max, age_count;
TC_FN void push(const uint8_t* part, uint32_t length) {
  if (length < 8 || le32w(part) != ::tc::worm::VOTE_MAGIC) return;
  const uint32_t n = le32w(part + 4);
  if (n > ROW_MAX || 8 + n > length || n < ::tc::worm::HEAD_BYTES + 2) return;
  const uint8_t* row = part + 8;
  ::tc::worm::Parsed w;
  if (!::tc::worm::parse(row, n, w) || w.kind != ::tc::worm::WORM_KIND) { ++dropped; return; }
  const uint32_t slot = ::tc::worm::le16(w.body);
  if (w.seq <= last_seq[slot]) { ++duplicates; return; }     // a re-sent vote carries the same section
  const uint32_t t = *reinterpret_cast<volatile uint32_t*>(&tail);
  if (t - *reinterpret_cast<volatile uint32_t*>(&head) >= INBOX) { ++dropped; return; }
  for (uint32_t i = 0; i < n; ++i) rows[t % INBOX][i] = row[i];
  lengths[t % INBOX] = n; received_ns[t % INBOX] = clock_ns(); card_ns[t % INBOX] = ::tc::worm::le64w(w.body + 28);
  last_seq[slot] = w.seq; ++received;
  __threadfence();
  *reinterpret_cast<volatile uint32_t*>(&tail) = t + 1;
}
}  // namespace tc::worm::inbox
