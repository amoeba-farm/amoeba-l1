#pragma once
// P4 (TC_BOOK_PAR): tc::valid_book_structure(m), the
// same boolean for every MarketState, computed by the whole grid in a fixed number of grid syncs
// instead of one thread walking every list.
//
// What the sequential check accepts (state_commitment.cuh), as conditions on the slot graph
// s -> orders[s].next and the 2*TICKS + 1 list heads (every level's head, then free_head):
//   S0 pad == 0; S5 no preflight marker set;
//   S1 the walk of every list from its head visits only slots < ORDERS and none twice overall;
//   S2 every book order (on a level's list): prev == its predecessor on the list (NIL for the
//      head), account < ACCOUNTS, remaining != 0, position > the predecessor's (0 for the head)
//      and <= executed;
//   S3 every level's tail == its list's last slot (NIL when empty);
//   S4 live (book orders visited) == m.live, live + free == ORDERS, best_bid / best_ask == the
//      highest non-empty bid level / lowest non-empty ask level (NIL when none).
// S1 with live + free == ORDERS says: the lists are disjoint simple paths that cover every slot.
// That holds iff
//   P1 every slot's next is NIL or < ORDERS, and every non-NIL head is < ORDERS;
//   P2 every slot is pointed to exactly once (by one head or one slot's next): in-degree 1;
//   P3 every slot reaches NIL (no cycle).
// (=>: every slot is visited, so its next was followed: P1; each visit enters a slot by exactly
// one edge and every edge is followed: P2; walks end: P3. <=: with P1-P3 the graph is a union of
// paths, each begun by the one head pointing at its first slot, disjoint, covering every slot.)
// P3 by pointer jumping: after r rounds a slot at distance d from its list's end knows that end
// iff d < 2^r; d <= ORDERS - 1 < 2^12, so 12 rounds. The end names the list (the head whose end
// it is), so each slot knows its list and its predecessor (recorded by the one edge into it):
// S2, S3, S4 are then local checks and two reductions. With P1-P3, live + free == ORDERS holds.
// The scratch is job scratch (not state, never hashed); its contents never change the result.
// Maker slots (quotes outside the FIFO positions) take the sequential check: no build reaches this
// with TC_MAKER_SLOTS (execute_prefixes' slots path is walk_slots_window, which does not check).
#include "../state_commitment.cuh"
#include "group.cuh"
#include <type_traits>

namespace tc::parallel::book {
constexpr uint32_t LISTS = 2 * TICKS + 1;      // list L < 2*TICKS: levels[L / TICKS][L % TICKS]; 2*TICKS: free
constexpr uint32_t FROM_HEAD = 0x80000000u;    // pred: pointed to by list L's head (FROM_HEAD | L)
#if TC_WIDE_BOOK
// A wide book (tc.cuh TC_MARKET_ORDERS): log2(ORDERS) rounds, and the jump word is 64 bits (BookJump) so that
// DONE | distance | slot still fits; a jump without distance is DONE | slot as before (low 31 bits the slot).
constexpr BookJump DONE = BookJump(1) << 63;   // jump: the list's end is known (DONE | end)
constexpr uint32_t rounds_for(uint32_t n) { return n <= 1 ? 0 : 1 + rounds_for(n / 2); }
constexpr uint32_t ROUNDS = rounds_for(ORDERS);
static_assert(ORDERS == (1u << ROUNDS) && LISTS < FROM_HEAD, "log2(ORDERS) rounds cover the longest list");
constexpr BookJump SLOT_MASK = (BookJump(1) << ROUNDS) - 1;
constexpr BookJump DISTANCE_MASK = ~(DONE | SLOT_MASK);
static_assert(2 * ROUNDS < 63, "a slot and its tail distance fit below DONE");
#else
constexpr uint32_t DONE = 0x80000000u;         // jump: the list's end is known (DONE | end)
constexpr uint32_t ROUNDS = 12;
static_assert(ORDERS <= (1u << ROUNDS) && ORDERS < DONE && LISTS < FROM_HEAD, "12 rounds cover the longest list");
constexpr uint32_t SLOT_MASK = (1u << ROUNDS) - 1;
constexpr uint32_t DISTANCE_MASK = ~(DONE | SLOT_MASK);
static_assert(2 * ROUNDS < 31, "a slot and its tail distance fit below DONE");
#endif
template<bool MeasureDistance>
TC_FN uint32_t jump_slot(BookJump jump) {
  if constexpr (MeasureDistance) return uint32_t(jump & SLOT_MASK);
  return uint32_t(jump & ~DONE);
}
TC_FN uint32_t jump_distance(BookJump jump) { return uint32_t((jump & DISTANCE_MASK) >> ROUNDS); }
struct Work {
  uint32_t indeg[ORDERS], pred[ORDERS];
  BookJump jump[2][ORDERS];
  uint32_t owner[ORDERS];
  uint32_t fail, live, bid, ask;  // bid: highest non-empty bid price + 1 (0 none); ask: lowest (NIL none)
};
#if !TC_UNIFIED
// (TC_UNIFIED: the grid book check over MarketState; the engine root checks each section's book itself, uni::book_sound.)
TC_FN uint32_t head_of(const MarketState* m, uint32_t L) {
  return L < 2 * TICKS ? m->levels[L / TICKS][L % TICKS].head : m->free_head;
}
TC_FN void fail(Work* b) { *reinterpret_cast<volatile uint32_t*>(&b->fail) = 1; }

// Every thread of the group calls it (the grid in the runtime; a block in the equivalence fixture's
// block configurations); *result (rank 0) is valid_book_structure(*m) after the return's sync.
// MeasureDistance carries the number of traversed edges in the same pointer-jump word.
template<typename Group = GridGroup, bool MeasureDistance = false>
static __device__ __noinline__ void check(const MarketState* m, Work* b, uint32_t* result, Group grid) {
  const uint32_t r0 = grid.rank(), n = grid.size();
#if TC_MAKER_SLOTS
  if (!r0) *result = valid_book_structure(*m);
  (void)b; (void)n; grid.sync(); return;
#endif
  for (uint32_t s = r0; s < ORDERS; s += n) { b->indeg[s] = 0; b->owner[s] = NIL; }
  if (!r0) { b->fail = 0; b->live = 0; b->bid = 0; b->ask = NIL; }
  grid.sync();
  // P1, the edges into each slot (P2's counts and the predecessor), S0, S5, the best levels.
  for (uint32_t s = r0; s < ORDERS; s += n) {
    const uint32_t x = m->orders[s].next;
    if (x == NIL) b->jump[0][s] = DONE | s;
    else if (x >= ORDERS) { fail(b); b->jump[0][s] = DONE | s; }
    else {
      atomicAdd(&b->indeg[x], 1u);
      b->pred[x] = s;
      b->jump[0][s] = MeasureDistance ? x | (BookJump(1) << ROUNDS) : x;
    }
  }
  for (uint32_t L = r0; L < LISTS; L += n) {
    const uint32_t h = head_of(m, L);
    if (h == NIL) continue;
    if (h >= ORDERS) { fail(b); continue; }
    atomicAdd(&b->indeg[h], 1u); b->pred[h] = FROM_HEAD | L;
    if (L < TICKS) atomicMax(&b->bid, L + 1);
    else if (L < 2 * TICKS) atomicMin(&b->ask, L - TICKS);
  }
#if TC_HAS_BALANCE_PREFLIGHT
  for (uint32_t a = r0; a < ACCOUNTS; a += n) if (m->preflight.marked[a]) fail(b);
#endif
  if (!r0 && m->pad != 0) fail(b);
  grid.sync();
  // P2, and P3's rounds.
  for (uint32_t s = r0; s < ORDERS; s += n) if (b->indeg[s] != 1) fail(b);
  for (uint32_t r = 0; r < ROUNDS; ++r) {
    const BookJump* from = b->jump[r & 1]; BookJump* to = b->jump[(r + 1) & 1];
    for (uint32_t s = r0; s < ORDERS; s += n) {
      const BookJump v = from[s];
#ifdef TC_BOOK_PAR_BREAK_ROUNDS
      // Broken build (K3): one round short: lists longer than 2^11 slots look cyclic.
      const bool stop = (v & DONE) || r + 1 == ROUNDS;
#else
      const bool stop = v & DONE;
#endif
      if (stop) to[s] = v;
      else {
        const BookJump next = from[jump_slot<MeasureDistance>(v)];
        if constexpr (MeasureDistance) to[s] = next + (v & DISTANCE_MASK);
        else to[s] = next;
      }
    }
    grid.sync();
  }
  const BookJump* end = b->jump[ROUNDS & 1];
  // P3; each list's end named by its head; S3.
  for (uint32_t s = r0; s < ORDERS; s += n) {
#ifndef TC_BOOK_PAR_BREAK_CYCLE
    if (!(end[s] & DONE)) fail(b);
#endif
  }
  for (uint32_t L = r0; L < LISTS; L += n) {
    const uint32_t h = head_of(m, L);
    uint32_t last = NIL;
    if (h != NIL) {
      if (h >= ORDERS || !(end[h] & DONE)) { fail(b); continue; }
      last = jump_slot<MeasureDistance>(end[h]); b->owner[last] = L;
    }
    if (L < 2 * TICKS && m->levels[L / TICKS][L % TICKS].tail != last) fail(b);
  }
  grid.sync();
  // S2 and the live count.
  uint32_t live = 0;
  for (uint32_t s = r0; s < ORDERS; s += n) {
    const BookJump v = end[s];
    if (!(v & DONE)) continue;  // refused above (or, broken K1, not seen)
    const uint32_t L = b->owner[jump_slot<MeasureDistance>(v)];
    if (L == NIL) { fail(b); continue; }
    if (L == 2 * TICKS) continue;  // the free list: nothing else is checked on it
    ++live;
    const Order& o = m->orders[s];
    const uint32_t p = b->pred[s];
    const bool first = p & FROM_HEAD;
    if (!first && p >= ORDERS) { fail(b); continue; }  // never on a graph that passed P2 (bounds only)
#ifndef TC_BOOK_PAR_BREAK_PREV
    if (o.prev != (first ? NIL : p)) fail(b);
#endif
    const uint64_t before = first ? 0 : m->orders[p].position;
    if (o.account >= ACCOUNTS || !o.remaining || o.position <= before || o.position > m->executed) fail(b);
  }
  const unsigned mask = __activemask();
  live = __reduce_add_sync(mask, live);
  if ((threadIdx.x & 31) == unsigned(__ffs(mask) - 1) && live) atomicAdd(&b->live, live);
  grid.sync();
  if (!r0) {
    const uint32_t best_bid = b->bid ? b->bid - 1 : NIL;
    *result = !*reinterpret_cast<volatile uint32_t*>(&b->fail) && b->live == m->live && best_bid == m->best_bid &&
              b->ask == m->best_ask;
  }
  grid.sync();
}
#endif  // !TC_UNIFIED
} // namespace tc::parallel::book
