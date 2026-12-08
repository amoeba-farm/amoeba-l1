// The leader's tentative state copied lazily from the execution job (TC_LAZY_TENTATIVE: S2,
// S5a windows, S5c bounded settle): lazy_tentative, lazy_window, settle_copy, lazy_settle.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
#if TC_LAZY_TENTATIVE
// Slice S2 (TC_LAZY_TENTATIVE, tc.cuh, ranked change 1): the
// leader's execution state, consumed from the execution job one order at a
// time, is held as a pointer to the job's output and copied into a.tentative
// only when something reads it (lazy_settle), not once per order. The pointer
// never outlives advance_window, and the job's outputs stay put until the next
// window is queued, which settles first. Same state, copied less often.
namespace tc::consensus {
__device__ const void* lazy_tentative[8];
#if TC_S5A_WINDOW
// S5a sub-slice 2 (TC_S5A_WINDOW, tc.cuh): the job writes one end state a
// window (TentativeJob::Cache::end), none per output. While the leader is
// inside a window, a.tentative stays at output `from` (0: the window's parent)
// and this record says how many outputs the stream has taken. lazy_settle
// re-applies outputs from..taken-1 (lazy_replay: the same requests, the
// scalar path, each admission and position checked against the job's); once
// the window is taken to its end, the end state is held as before.
struct LazyWindow { const auth::Request* requests; const uint64_t* positions; const uint32_t* admissions; uint32_t from, taken, count, pad; };
__device__ LazyWindow lazy_window[8];
// Per validator: 0 windows taken to their end, 1 mid-window replays, 2 events
// replayed, 3 replays that disagreed with the job (each also an ACTOR_STATE
// error). Diagnostic only (runtime.cu tc_s5a_window_counts).
__device__ unsigned long long lazy_counts[8][4];
#if TC_S5B
// S5b diagnostics (runtime.cu tc_s5b_heads): the execution job's window heads.
// 0 signed, 1 not signed: a leaf failed, 2 not signed: sign_window refused,
// 3 not signed: the stop word, 4 the largest signed window, 5 the largest
// refused, 6 the last refused window's job count; 7 leaf receipts of a signed
// head that failed window_receipt, 8 0xffff less the smallest such leaf index, 9 the largest,
// 10 leaf receipts that passed; 11 events the leader signed alone (no window
// receipt). Counts only.
__device__ unsigned long long s5b_heads[16];
#endif
template<typename A> __device__ __noinline__ void lazy_replay(A& a, const auth::Request* requests, const uint64_t* positions,
                                                              const uint32_t* admissions, uint32_t from, uint32_t taken);
template<typename A> TC_FN const LazyWindow* lazy_pending(const A& a, const auth::Request* requests) {
  const uint32_t i = a.link.identity;
  return i < 8 && lazy_window[i].taken && lazy_window[i].requests == requests ? &lazy_window[i] : nullptr;
}
#endif
#if TC_S5C_SETTLE_BOUNDED
// S5c (item 3, the leader's receipt stage): the held end state is copied into
// a.tentative bounded by what changed. r89: emit_window's lazy_settle copied
// the whole auth::State (receipts[H] with it) on one thread, ~74 M cycles a
// window at H = 16,384. The held state is the window's parent (a.tentative,
// S5a: "a.tentative stays at output `from`") with the window's events applied,
// so every receipt slot but those of the positions it executed is the same:
// everything outside `receipts` is copied, and of `receipts` only the slots of
// positions (dst.executed, src.executed]. Otherwise (the held state behind, or
// a whole ring or more ahead, or the slot at dst's last position not equal), whole.
// Per validator: [bounded, whole, check mismatches, bytes copied].
__device__ unsigned long long tc_settle_diag[8][4];
template<typename T> TC_FN void words_copy(T* dst, const T* src, size_t bytes) {
  // 8-byte words (State is 8-byte aligned); the tail byte-wise.
  auto* d = reinterpret_cast<uint64_t*>(dst); auto* s = reinterpret_cast<const uint64_t*>(src);
  const size_t n = bytes / 8; for (size_t k = 0; k < n; ++k) d[k] = s[k];
  auto* db = reinterpret_cast<uint8_t*>(dst) + 8 * n; auto* sb = reinterpret_cast<const uint8_t*>(src) + 8 * n;
  for (size_t k = 8 * n; k < bytes; ++k) *db++ = *sb++;
}
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN void settle_copy(auth::State<R,S,H>& dst, const auth::State<R,S,H>& src, uint32_t v) {
  using St = auth::State<R,S,H>;
  static_assert(alignof(St) >= 8 && offsetof(St, receipts) % 8 == 0 && sizeof(src.receipts[0]) % 8 == 0, "State words");
  const uint64_t from = dst.market.executed, to = src.market.executed;
  bool bounded = to >= from && to - from < H;
  if (bounded && from) {
    const auto& x = dst.receipts[(from - 1) % H]; const auto& y = src.receipts[(from - 1) % H];
    const auto* xb = reinterpret_cast<const uint8_t*>(&x); const auto* yb = reinterpret_cast<const uint8_t*>(&y);
    for (size_t k = 0; k < sizeof(x) && bounded; ++k) bounded = xb[k] == yb[k];
  }
  const uint32_t vi = v < 8 ? v : 7;
  if (!bounded) { dst = src; atomicAdd(&tc_settle_diag[vi][1], 1ull); atomicAdd(&tc_settle_diag[vi][3], (unsigned long long)sizeof(St)); return; }
  const size_t r0 = offsetof(St, receipts), r1 = r0 + sizeof(src.receipts);
  auto* d = reinterpret_cast<uint8_t*>(&dst); auto* s = reinterpret_cast<const uint8_t*>(&src);
  words_copy(d, s, r0);
  words_copy(d + r1, s + r1, sizeof(St) - r1);
  size_t copied = r0 + (sizeof(St) - r1);
#ifndef TC_BREAK_S5C_SETTLE_BOUNDED
  for (uint64_t p = from + 1; p <= to; ++p) { words_copy(&dst.receipts[(p - 1) % H], &src.receipts[(p - 1) % H], sizeof(src.receipts[0])); copied += sizeof(src.receipts[0]); }
#else
  // broken build: the new positions' receipt slots are not copied
#endif
  atomicAdd(&tc_settle_diag[vi][0], 1ull); atomicAdd(&tc_settle_diag[vi][3], (unsigned long long)copied);
#if TC_S5C_SETTLE_CHECK
  // Check builds: the bounded copy is the whole copy, byte for byte.
  unsigned long long bad = 0;
  for (size_t k = 0; k < sizeof(St); ++k) bad += d[k] != s[k];
  if (bad) atomicAdd(&tc_settle_diag[vi][2], bad);
#endif
}
#endif
template<typename A> TC_FN void lazy_settle(A& a) {
  const uint32_t i = a.link.identity;
#if TC_S5A_WINDOW
  if (i < 8 && lazy_window[i].taken) {
    auto& w = lazy_window[i]; lazy_replay(a, w.requests, w.positions, w.admissions, w.from, w.taken); w.taken = 0; ++lazy_counts[i][1];
  }
#endif
#if TC_S5C_SETTLE_BOUNDED
  if (i < 8 && lazy_tentative[i]) { settle_copy(a.tentative, *static_cast<const decltype(a.tentative)*>(lazy_tentative[i]), i); lazy_tentative[i] = nullptr; }
#else
  if (i < 8 && lazy_tentative[i]) { a.tentative = *static_cast<const decltype(a.tentative)*>(lazy_tentative[i]); lazy_tentative[i] = nullptr; }
#endif
}
template<typename A, typename S> TC_FN void lazy_hold(A& a, const S& state) {
  const uint32_t i = a.link.identity;
  if (i < 8) lazy_tentative[i] = &state; else a.tentative = state;
}
template<typename A> TC_FN uint64_t lazy_executed(const A& a) {
  const uint32_t i = a.link.identity;
#if TC_S5A_WINDOW
  if (i < 8 && lazy_window[i].taken) return lazy_window[i].positions[lazy_window[i].taken - 1];
#endif
  return i < 8 && lazy_tentative[i] ? static_cast<const decltype(a.tentative)*>(lazy_tentative[i])->market.executed : a.tentative.market.executed;
}
#if TC_FORMAT_B
// The leader's execution state as it stands (held or settled), read without copying.
template<typename A> TC_FN const decltype(A::tentative)& lazy_current(const A& a) {
  const uint32_t i = a.link.identity;
  return i < 8 && lazy_tentative[i] ? *static_cast<const decltype(a.tentative)*>(lazy_tentative[i]) : a.tentative;
}
#endif
#if TC_S5A
// S5a sub-slice 2a: a follower's output from the execution job is read in place
// (finish_tentative) and copied once into a.tentative, not first into
// stream_candidate and then into a.tentative (two whole States per order).
// The output stays put until the next window is queued, and finish_tentative
// takes the pointer right after the call that set it.
__device__ const void* follow_output[8];
template<typename A, typename S> TC_FN void follow_hold(A& a, const S& state) {
  const uint32_t i = a.link.identity;
  if (i < 8) follow_output[i] = &state; else a.stream_candidate = state;
}
template<typename A> TC_FN const decltype(A::stream_candidate)& follow_take(A& a) {
  const uint32_t i = a.link.identity;
  if (i >= 8 || !follow_output[i]) return a.stream_candidate;
  const auto* held = static_cast<const decltype(a.stream_candidate)*>(follow_output[i]); follow_output[i] = nullptr;
#if defined(TC_BREAK_S5A_FOLLOW_STALE)
  // Broken build: the follower checks and takes stream_candidate, which nothing writes under the switch.
  (void)held; return a.stream_candidate;
#else
  return *held;
#endif
}
#endif
} // namespace tc::consensus
#endif

