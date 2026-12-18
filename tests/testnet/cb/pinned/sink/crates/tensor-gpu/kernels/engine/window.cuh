#pragma once
#if TC_SPOT && defined(TC_ENGINE) && TC_ENGINE
#error "TC_SPOT: the engine's window walk (engine/window.cuh) is not ported to the spot rows yet (docs/markets.md)"
#endif
// The engine as the runtime's window walk.
//
// engine::window does what parallel/walk.cuh walk_window's lane-0 loop does (walk_event
// for every trade of the window, in order, on one market) and writes the same things:
// each trade's 64-byte outcome with a zero digest (its first 32 bytes are tc::apply_event's),
// its fills (24 bytes each, in fill order, at fill_start[i]), the fill count, and the
// market as tc leaves it, byte for byte (preflight scratch and collateral sums included).
// The leaves are then hashed by the caller exactly as before (walk.cuh walk_leaf).
//
// Lanes (each exact; which one runs is scheduling only, never a rule):
//  * serial: bp_walk's tuned walk (lanes.cuh Walker) on the walking block (block 0 of the
//    group): thread 0 walks, warp 1 stages the events when the block has one and the ring
//    has shared memory;
//  * contested: ip_core (contested.cuh) over the whole group, for runs of events the
//    classification calls friendly (taker bursts at the touch, quote updates);
//  * adaptive: ih_step's segmentation and cost model, the serial lane between segments.
// With TC_COLLATERAL alone the engine uses the serial lane (co_admits is ordered per account
// and the contested lane does not build that prefix).
//
// Where the walking block keeps things (test-size choice, labelled; never a rule): from the
// dynamic shared memory the launch gave (%dynamic_smem_size):
//  * TC_ENGINE_RESIDENT 2 (default; A100): the market's committed prefix (header, levels,
//    orders, accounts: 131,136 bytes) plus the index, bitmap and ring: 164,160 bytes, as
//    bp_walk. With collateral the accounts row is 32 bytes and that would be 180,544: over
//    the A100's 166,912, so with collateral 2 keeps the book (header, levels, orders) only.
//  * TC_ENGINE_RESIDENT 1: the book only (114,752 + 33,024 bytes).
//  * TC_ENGINE_RESIDENT 0 (the RTX 3090 test size: 99 KB a block): the market stays in
//    global memory; the index, bitmap and ring take 33,024 bytes of shared memory.
//  * no dynamic shared memory at all (the runtime's launch today): everything in global
//    memory (Work below), no ring.
#include "lanes.cuh"
#include "contested.cuh"
#include "../parallel/group.cuh"

#ifndef TC_ENGINE_RESIDENT
#define TC_ENGINE_RESIDENT 2
#endif

namespace tc::engine {
#if TC_COLLATERAL
constexpr uint32_t RESIDENT_FULL = offsetof(MarketState, accounts);
#else
constexpr uint32_t RESIDENT_FULL = offsetof(MarketState, preflight);
#endif
constexpr uint32_t RESIDENT_BYTES = TC_ENGINE_RESIDENT >= 2 ? RESIDENT_FULL
                                   : TC_ENGINE_RESIDENT == 1 ? uint32_t(offsetof(MarketState, accounts)) : 0u;
static_assert(RESIDENT_BYTES % 16 == 0, "whole 16-byte words");
constexpr uint32_t SCRATCH_SHARED = sizeof(IndexScratch) + BM_WORDS * 8 + RING_BYTES;
// The dynamic shared memory a launch gives for this build's full layout.
constexpr uint32_t SHARED_BYTES = RESIDENT_BYTES + SCRATCH_SHARED;

#if TC_ENGINE_RESIDENT == 0
#if TC_WIDE_BOOK
// A wide book's cancel index (11 bytes a slot) does not fit a block's shared memory: the walking block
// uses the window's own index in global memory (Work::index, the one resolve_cancel_refs builds) and
// keeps the bitmap and the staging ring here. Where it lives is never a rule.
#if TC_MARKET_ACCOUNTS <= 1024
#error "a wide book (TC_MARKET_ORDERS > 4096) is built only with more than 1,024 accounts (no contested lane)"
#endif
struct alignas(16) SerialScratch {
  uint64_t bitmap[BM_WORDS];
#if !TC_PACKED_PENDING_REPLACE
  uint4 ring[2 * RING];
#endif
};
static_assert(sizeof(SerialScratch) == BM_WORDS * 8 + (TC_PACKED_PENDING_REPLACE ? 0 : RING_BYTES), "serial scratch layout");
#else
// Some launchers provide zero dynamic shared memory. Keep the index, bitmap
// and staging ring within the same resident block on those launches too.
struct alignas(16) SerialScratch {
  IndexScratch index;
  uint64_t bitmap[BM_WORDS];
#if !TC_PACKED_PENDING_REPLACE
  uint4 ring[2 * RING];
#endif
};
static_assert(sizeof(SerialScratch) == SCRATCH_SHARED - (TC_PACKED_PENDING_REPLACE ? RING_BYTES : 0), "serial scratch layout");
#endif
__shared__ SerialScratch serial_scratch;
#endif

// Below this many trades the serial lane cancels by tc's level scan instead of building
// the index (scheduling only: both are exact). The runtime's windows are 32 to 16,384.
constexpr uint32_t INDEX_MIN = 256;
// The contested lane's scratch is kept only for windows of at least this many trades.
constexpr uint32_t CONTESTED_MIN_TILE = 1024;

#if TC_CONTESTED_ON && TC_WIDE_BOOK
// A wide book is built only with more than 1,024 accounts, where window() never takes the contested lane
// (its ACCOUNTS <= 1024 guards): none of its scratch is kept (it would be sized by ORDERS).
template<uint32_t Tile> constexpr size_t contested_bytes() { return 16; }
#elif TC_CONTESTED_ON
template<uint32_t Tile> constexpr size_t contested_bytes() {
  if constexpr (Tile < CONTESTED_MIN_TILE) return 16;
  // A large roster only takes the ordered lane. That lane still stages the
  // opening maker for each book slot and its completion word in this view.
#if TC_CB_SLIM_LIVE_SINK
  if constexpr (ACCOUNTS > 1024)
    return sizeof(OpeningMaker) * ORDERS + sizeof(uint32_t);
#endif
  return ip::view_bytes(Tile, ORDERS + Tile);
}
#else
template<uint32_t Tile> constexpr size_t contested_bytes() { return 16; }
#endif

// The engine's global scratch for one window of up to Tile trades (lives in the runtime's
// WalkWork under TC_ENGINE). Not state: nothing here is committed or kept between windows.
#if TC_RANGES
#include "range_window.cuh"
#endif
template<uint32_t Tile> struct Work {
#if TC_RANGES
  RangeWindow<Tile> rg;
#endif
  IndexScratch index;
  uint64_t bitmap[BM_WORDS];
  // words: 0 validation flags (bit 0 near overflow, bit 1 opening cancel), 1 the lane taken (1 serial, 2 adaptive, 3 opening FIFO capacity),
  // 2 the fill counter between lanes, 3 segments converged, 4 segments tried
  uint32_t words[8];
#if TC_CO_CAPACITY_TILES && TC_PACKED_CAPACITY_SHAPE
  uint32_t capacity_shape_bits;
#endif
#if TC_ENGINE_BRANCH_TIMING
  unsigned long long ordered_done, other_done;
#endif
  unsigned long long stats[32];
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  // Diagnostics only (TC_WALK_DIAG; never read by a rule): this window's spans in ns of the
  // device's global timer, read by parallel/prefix.cuh's per-window line. See DIAG_* below.
  unsigned long long diag[12];
#endif
  uint8_t reasons[(Tile + 15) / 16 * 16];
  SlotLink rest_slots[Tile];
  uint32_t cancel_refs[Tile];  // packed streamed LIMITs reuse their own row after successful placement
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
  uint8_t margin_accounts[ACCOUNTS];  // one immutable opening certificate bit per side
#endif
#if TC_CO_SERIAL_MARGIN_BOUND
  unsigned long long margin_failed[2];
#if TC_MARKET_ACCOUNTS > 1024
  uint64_t margin_bids[ACCOUNTS + 1], margin_asks[ACCOUNTS + 1];
  uint32_t active_accounts[Tile + ORDERS];
  uint32_t active_stamp[ACCOUNTS];
  uint32_t active_count, active_epoch, active_accounts_complete;
#endif
#ifndef TC_BREAK_CO_NET_SIDES
  EndpointBalance endpoints[ACCOUNTS];
  unsigned long long endpoint_lots;
  uint32_t endpoint_unsupported, endpoint_unsafe;
#endif
#endif
  alignas(16) uint8_t view[contested_bytes<Tile>()];
#if TC_COLLATERAL && TC_CONTESTED_ON
  // P4.11: the contested lane's admission check (contested.cuh co_verify): its effects (at most two
  // a fill plus one an event) and the live count before each event. Scratch, never state.
  ip::CoWork co;
#if TC_WIDE_BOOK || (TC_CB_SLIM_LIVE_SINK && TC_MARKET_ACCOUNTS > 1024)
  ip::CoEff co_eff[1];  // window() never dispatches the contested lane
  long long co_live[1];
#else
  ip::CoEff co_eff[Tile >= CONTESTED_MIN_TILE ? 2 * (ORDERS + Tile) + Tile : 1];
  long long co_live[Tile >= CONTESTED_MIN_TILE ? Tile + 1 : 1];
#endif
#if TC_CO_PREFIX_SCAN
  // The serial endpoint packing check can also borrow order[0] when the
  // original effect buffer covered the roster. Preserve that dispatch.
  static constexpr uint32_t EFFECTS = Tile >= CONTESTED_MIN_TILE ? 2 * (ORDERS + Tile) + Tile : 1;
  static constexpr uint32_t ORDER_WORDS =
#if TC_CB_SLIM_LIVE_SINK
      !TC_WIDE_BOOK && ACCOUNTS > 1024 && EFFECTS >= ACCOUNTS
      ? ACCOUNTS :
#endif
      sizeof(co_eff) / sizeof(ip::CoEff);
  uint64_t co_order[2][ORDER_WORDS];
  ip::CoPrefix co_prefix[sizeof(co_eff) / sizeof(ip::CoEff) + 1];
#endif
#endif
};

// Scheduling inputs (never rules). lmin: 0 the cost model, else the shortest segment (a
// test override, as ih_step's); grant: SMs the market may use alone, 0 the group's blocks;
// ncls: 0 the cost model's classification floor, else this; index_min: as INDEX_MIN;
// lane: 0 the choice, 1 the serial lane always.
struct Options {
  uint32_t lmin = 0, grant = 0, ncls = 0, index_min = INDEX_MIN, lane = 0;
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
  // P4.8: the book check's map of the window's opening book (null: build the index by levels)
  const BookJump* map_end = nullptr;
  const uint32_t* map_owner = nullptr;
  bool private_plain_book = false;
#endif
};
// The runtime's options (parallel/walk.cuh's hook): the cost model's own choice unless a
// test build sets TC_ENGINE_LMIN (the shortest segment, and the window size from which the
// adaptive step is eligible) and TC_ENGINE_NCLS (the classification floor): scheduling
// only, as the fixture's ad* configurations (the A100 cost model never takes the contested
// lane below 8,192-16,384 trades, so a 3090 run at H <= 8,192 needs them to reach it).
TC_FN Options runtime_options() {
  Options o;
#ifdef TC_ENGINE_LMIN
  o.lmin = TC_ENGINE_LMIN;
#endif
#ifdef TC_ENGINE_NCLS
  o.ncls = TC_ENGINE_NCLS;
#endif
  return o;
}
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
// Work::diag slots (ns): 0 validation pass + bound test, 1 serial setup (image, bitmap,
// index build), 2 serial walk, 3 store + preflight-scratch rebuild, 4 adaptive: index +
// classification, 5 adaptive: contested segments (estimate + ip_core), 6 adaptive: serial
// stretches with their setups, 7 adaptive: scratch_par; counts: 8 events in converged
// segments, 9 events walked serially, 10 index built (1) or level scans (0).
enum : uint32_t { DIAG_VALIDATE, DIAG_SETUP, DIAG_WALK, DIAG_STORE, DIAG_CLASSIFY, DIAG_CONTESTED, DIAG_SERIAL,
                  DIAG_SCRATCH, DIAG_CONV_EVENTS, DIAG_SERIAL_EVENTS, DIAG_INDEX };
TC_FN unsigned long long diag_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define TC_ENGINE_DIAG_AT(var) const unsigned long long var = diag_now()
#else
#define TC_ENGINE_DIAG_AT(var)
#endif

#if defined(TC_INDEX_PAR) && TC_INDEX_PAR && TC_MAKER_SLOTS
#error "TC_INDEX_PAR: the book check's map is not made with maker slots (book_check.cuh)"
#endif
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG && !((defined(TC_WALK_DIAG) && TC_WALK_DIAG) && (defined(TC_INDEX_PAR) && TC_INDEX_PAR))
#error "TC_INDEX_DIAG needs TC_WALK_DIAG and TC_INDEX_PAR"
#endif
TC_FN uint32_t nblk_of(const parallel::BlockGroup&) { return 1; }
TC_FN uint32_t nblk_of(const parallel::GridGroup&) { return gridDim.x; }
TC_FN uint32_t blk_of(const parallel::BlockGroup&) { return 0; }
TC_FN uint32_t blk_of(const parallel::GridGroup&) { return blockIdx.x; }

struct Place {
  MarketState* m;   // the book the walker reads and writes
  Balance* acc;     // the balances it moves
  IndexScratch* ws;
  uint64_t* bm;
  uint4* ring;      // null: no staging ring
  uint32_t resident;  // bytes of the market image in shared memory (0: none)
};
TC_FN Place place_of(MarketState* home, IndexScratch* gindex, uint64_t* gbm) {
  uint32_t dyn;
  asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
  extern __shared__ uint4 tc_engine_shared[];
  uint8_t* sh = reinterpret_cast<uint8_t*>(tc_engine_shared);
  Place p;
  if (RESIDENT_BYTES && dyn >= SHARED_BYTES) {
    p.m = reinterpret_cast<MarketState*>(sh);
    p.resident = RESIDENT_BYTES;
    sh += RESIDENT_BYTES;
  } else {
    p.m = home;
    p.resident = 0;
  }
#if TC_HAS_BALANCE_PREFLIGHT
  p.acc = p.resident >= offsetof(MarketState, preflight) ? p.m->accounts : home->accounts;
#else
  p.acc = home->accounts;
#endif
  if (dyn >= p.resident + SCRATCH_SHARED) {
    p.ws = reinterpret_cast<IndexScratch*>(sh);
    p.bm = reinterpret_cast<uint64_t*>(sh + sizeof(IndexScratch));
    p.ring = reinterpret_cast<uint4*>(sh + sizeof(IndexScratch) + BM_WORDS * 8);
  } else {
#if TC_ENGINE_RESIDENT == 0 && TC_WIDE_BOOK
    (void)gbm;
    p.ws = gindex;
    p.bm = serial_scratch.bitmap;
#if TC_PACKED_PENDING_REPLACE
    p.ring = range_workspace.walk.ring;
#else
    p.ring = serial_scratch.ring;
#endif
#elif TC_ENGINE_RESIDENT == 0
    (void)gindex; (void)gbm;
    p.ws = &serial_scratch.index;
    p.bm = serial_scratch.bitmap;
#if TC_PACKED_PENDING_REPLACE
    p.ring = range_workspace.walk.ring;
#else
    p.ring = serial_scratch.ring;
#endif
#else
    p.ws = gindex;
    p.bm = gbm;
    p.ring = nullptr;
#endif
  }
  return p;
}
// The walking block: the image in (when resident), the bitmap, the index (when asked).
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
static __device__ __noinline__ void serial_setup(const Place& p, const MarketState* home, bool index,
                                                 const BookJump* map_end = nullptr, const uint32_t* map_owner = nullptr,
                                                 unsigned long long* index_ns = nullptr) {
#else
static __device__ __noinline__ void serial_setup(const Place& p, const MarketState* home, bool index) {
#endif
  if (p.resident) {
    // 8-byte words: the runtime's MarketState (PrefixWork::market) is only 8-byte aligned
    const unsigned long long* from = reinterpret_cast<const unsigned long long*>(home);
    unsigned long long* to = reinterpret_cast<unsigned long long*>(p.m);
    for (uint32_t i = threadIdx.x; i < p.resident / 8; i += blockDim.x) to[i] = __ldcg(&from[i]);
  }
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR && defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
  unsigned long long i0_ = 0;
  if (threadIdx.x == 0) i0_ = diag_now();
#endif
  if (index) index_clear(p.ws, threadIdx.x, blockDim.x);
  __syncthreads();
  build_bitmap(p.m, p.bm, threadIdx.x, blockDim.x);
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
  if (index && map_end) index_insert_slots(p.m, p.ws, map_end, map_owner, threadIdx.x, blockDim.x);
  else if (index) index_insert_levels(p.m, p.ws, threadIdx.x, blockDim.x);
#else
  if (index) index_insert_levels(p.m, p.ws, threadIdx.x, blockDim.x);
#endif
  __syncthreads();
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR && defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
  if (threadIdx.x == 0 && index_ns) *index_ns += diag_now() - i0_;
#endif
}
static __device__ __noinline__ void serial_store(const Place& p, MarketState* home) {
  if (p.resident) {
    const unsigned long long* from = reinterpret_cast<const unsigned long long*>(p.m);
    unsigned long long* to = reinterpret_cast<unsigned long long*>(home);
    for (uint32_t i = threadIdx.x; i < p.resident / 8; i += blockDim.x) to[i] = from[i];
  }
  __threadfence();
  __syncthreads();
}

#if TC_INDEX_PAR
// Opening orders and previous input positions are immutable identities. Slot
// liveness is still checked by the walker at the cancel's exact position.
template<uint32_t Tile, class Group>
static __device__ __noinline__ void resolve_cancel_refs(const MarketState* market, const TxVector* trades,
    const uint64_t* positions, uint32_t n, Work<Tile>& work, const Options& opt, Group group) {
  const uint32_t rank = group.rank(), size = group.size();
  auto* opening = &work.index;
  if (work.words[0] & 2u) {
    index_clear(opening, rank, size);
    for (uint32_t s = rank; s < ORDERS; s += size) opening->where[s] = Walker::ABSENT_LEVEL;
    group.sync();
    if (opt.map_end) index_insert_slots(market, opening, opt.map_end, opt.map_owner, rank, size);
    else index_insert_levels(market, opening, rank, size);
    group.sync();
  } else if (opt.map_end) {
    index_insert_slots<false>(market, opening, opt.map_end, opt.map_owner, rank, size);
  } else {
    for (uint32_t s = rank; s < ORDERS; s += size) opening->where[s] = Walker::ABSENT_LEVEL;
    group.sync();
    index_insert_levels<false>(market, opening, rank, size);
  }
  // Validation initialized every reference. With no cancels the opening
  // identities above are the only output this phase still needs to produce.
  if (work.words[0] & 4u) for (uint32_t i = rank; i < n; i += size) {
    const auto& e = trades[i];
    if (work.reasons[i] != OK || e.op != OP_CANCEL || !e.target || e.target >= positions[i]) continue;
    if (e.target < positions[0]) {
      for (uint32_t h = slot_home(e.target);; h = (h + 1) & (HSIZE - 1)) {
        const uint32_t slot = opening->table[h];
        if (!slot) break;
        if (market->orders[slot - 1].position == e.target) {
          if (opening->where[slot - 1] == (e.side << 10 | e.price)) work.cancel_refs[i] = slot - 1;
          break;
        }
      }
      continue;
    }
    const uint64_t offset = e.target - positions[0];
    uint32_t lo = 0;
    if (offset < i && positions[offset] == e.target) lo = uint32_t(offset);
    else {
      uint32_t hi = i;
      while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (positions[mid] < e.target) lo = mid + 1;
        else hi = mid;
      }
    }
    if (lo < i && positions[lo] == e.target && work.reasons[lo] == OK && trades[lo].op == OP_LIMIT &&
        trades[lo].side == e.side && trades[lo].price == e.price)
      work.cancel_refs[i] = lo | Walker::PENDING_SLOT;
  }
  group.sync();
}
#endif

#if TC_CO_SERIAL_MARGIN_BOUND && TC_MARKET_ACCOUNTS > 1024 && !defined(TC_BREAK_CO_NET_SIDES)
static __device__ uint32_t routed_funded_global[2 * ((ACCOUNTS + 31) / 32)];
#endif

#if TC_PACKED_PENDING_REPLACE
// Two warps sample 62 adjacent immutable pairs before selecting a compiled loop.
// The selector only schedules work. Both implementations apply every exact rule.
TC_FN bool select_pending_range(const TxVector* tx, uint32_t n) {
  const uint32_t t = threadIdx.x, lane = t & 31;
  bool crossed = false;
  if (t < 64) {
    const uint32_t i = (t < 32 ? n / 4 : (3u * n) / 4) + lane;
    const uint32_t op_side = uint32_t(tx[i].op) | uint32_t(tx[i].side) << 8;
    const uint32_t next = __shfl_down_sync(0xffffffffu, op_side, 1);
    const uint32_t price = tx[i].price;
    const uint32_t next_price = __shfl_down_sync(0xffffffffu, price, 1);
    const uint32_t side = op_side >> 8;
    crossed = lane != 31 && (op_side & 255u) == OP_LIMIT && side <= ASK
           && next == (OP_LIMIT | ((side ^ 1u) << 8))
           && (side == BID ? next_price <= price : next_price >= price);
  }
  return __syncthreads_count(crossed) >= 24;
}
#endif

// The walking block, every thread: events [i0, i1) on the serial lane, fills from k.
// Returns the fill counter after them.
template<bool Pending = false>
static __device__ __noinline__ uint32_t serial_range(const Place& p, MarketState* home, const TxVector* ev,
                                                     const uint8_t* reasons, const uint64_t* positions, Outcome* out,
                                                     FillRecord* fills, uint32_t* fill_start, uint32_t i0, uint32_t i1,
                                                     uint32_t k, bool unsafe, bool index, bool margin_certified = false,
                                                     SlotLink* rest_slots = nullptr, const uint8_t* margin_accounts = nullptr,
                                                     EndpointBalance* endpoints = nullptr,
                                                     uint32_t* cancel_refs = nullptr,
                                                     OpeningMaker* opening = nullptr, uint32_t* packed_ran = nullptr,
                                                     bool bounded_endpoints = false,
                                                     const uint32_t* active_accounts = nullptr, uint32_t active_count = 0) {
#if TC_PACKED_PENDING_REPLACE
  auto& ring_words = range_workspace.walk.market.ring_words;
  auto& k_after = range_workspace.walk.market.k_after;
#else
  __shared__ uint32_t ring_words[2], k_after;
#endif
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
  [[maybe_unused]] constexpr uint32_t funded_words = (ACCOUNTS + 31) / 32;
#if TC_MARKET_ACCOUNTS > 1024
  auto& funded = routed_funded_global;
#elif TC_PACKED_PENDING_REPLACE
  auto& funded = range_workspace.walk.market.funded;
#else
  __shared__ uint32_t funded[2 * funded_words];
#endif
#endif
  const uint32_t t = threadIdx.x;
  const bool staged = p.ring && blockDim.x >= 64;
  if (t == 0) { ring_words[0] = 0; ring_words[1] = 0; k_after = k; }
#if TC_COLLATERAL
#if TC_PACKED_PENDING_REPLACE
  auto& heads = range_workspace.walk.market.heads;
  auto& tails = range_workspace.walk.market.tails;
#else
  __shared__ SlotLink heads[2 * TICKS], tails[2 * TICKS];
#endif
  // With resolved cancel identities, the walker uses where[] but never the
  // hash buckets. Keep the exact physical links there for the ordered block.
  bool compact = p.ring && p.m == home && index && rest_slots && cancel_refs;
  if (compact) {
    bool invalid = false;
    for (uint32_t slot = t; slot < ORDERS; slot += blockDim.x) {
      const auto& order = p.m->orders[slot];
      invalid |= !slot_link_valid(order.next) || (!opening && !slot_link_valid(order.prev));
      if (!opening) {
        p.ws->table[slot] = pack_link(order.next);
        p.ws->table[ORDERS + slot] = pack_link(order.prev);
      }
    }
    for (uint32_t row = t; row < 2 * TICKS; row += blockDim.x) {
      const auto& level = p.m->levels[row / TICKS][row % TICKS];
      invalid |= !slot_link_valid(level.head) || !slot_link_valid(level.tail);
      heads[row] = pack_link(level.head);
      tails[row] = pack_link(level.tail);
    }
    compact = !__syncthreads_or(invalid);
  } else __syncthreads();
#if TC_WIDE_BOOK
  // No packed opening in a wide book (window() never passes one: it needs ORDERS <= 16383).
  (void)opening; (void)packed_ran; (void)bounded_endpoints; (void)active_accounts; (void)active_count;
#else
  if (opening) {
    if (!t) *packed_ran = compact;
    if (compact) {
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
      if (endpoints && margin_accounts && staged && i1 - i0 >= RING) {
#if TC_PACKED_SHARED_ENDPOINTS && TC_ENGINE_RESIDENT == 0 && TC_MARKET_ACCOUNTS <= 1024
        constexpr uint32_t needed = ACCOUNTS * sizeof(EndpointBalance);
        static_assert(needed < SCRATCH_SHARED);
        uint32_t dynamic;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dynamic));
        if (dynamic == needed) {
          extern __shared__ uint4 tc_engine_shared[];
          auto* cache = reinterpret_cast<EndpointBalance*>(tc_engine_shared);
          for (uint32_t a = t; a < ACCOUNTS; a += blockDim.x) cache[a] = endpoints[a];
          endpoints = cache;
        }
#endif
        // The endpoint path already proved full physical warps. Warp heads
        // own disjoint words, published with the packed opening descriptors.
        if constexpr (ACCOUNTS > 1024) {
#if TC_PACKED_ENDPOINT_UPPER
          if (!Pending && bounded_endpoints) {
            for (uint32_t idx = t; idx < active_count; idx += blockDim.x) {
              const uint32_t account = active_accounts[idx];
              const auto& g = home->agg[account];
              endpoints[account].room[BID] += int64_t(g.ask_lots) << ENDPOINT_ROOM_BITS;
              endpoints[account].room[ASK] += int64_t(g.bid_lots) << ENDPOINT_ROOM_BITS;
            }
          }
#endif
        } else {
          const uint32_t lane = t & 31;
          for (uint32_t word = t / 32; word < funded_words; word += blockDim.x / 32) {
            const uint32_t account = word * 32 + lane;
            const uint32_t mask = account < ACCOUNTS ? margin_accounts[account] : 0;
#if TC_PACKED_ENDPOINT_UPPER
            if (!Pending && bounded_endpoints && account < ACCOUNTS) {
              // Room is the low word. The high word bounds opposite resting lots,
              // starting from the opening and ignoring later cancels and self fills.
              const auto& g = home->agg[account];
              endpoints[account].room[BID] += int64_t(g.ask_lots) << ENDPOINT_ROOM_BITS;
              endpoints[account].room[ASK] += int64_t(g.bid_lots) << ENDPOINT_ROOM_BITS;
            }
#endif
            const uint32_t bid = __ballot_sync(0xffffffffu, mask & 1u);
            const uint32_t ask = __ballot_sync(0xffffffffu, mask & 2u);
            if (!lane) {
              funded[word] = bid;
              funded[funded_words + word] = ask;
            }
          }
        }
      }
#endif
      for (uint32_t slot = t; slot < ORDERS; slot += blockDim.x) {
        const uint32_t level = p.ws->where[slot];
        const auto& row = home->orders[slot];
        if (level != Walker::ABSENT_LEVEL) {
          opening[slot] = {row.position, row.account, uint16_t(level % TICKS), pack_link(row.prev)};
          set_maker(*p.ws, slot, slot + 1, row.account, row.remaining);
        } else p.ws->maker[slot] = 0;
        p.ws->where[slot] = pack_link(row.next);
      }
      __syncthreads();
    }
  }
#endif
#else
  __syncthreads();
#endif
  Ring ring{p.ring, &ring_words[0], &ring_words[1]};
#if TC_COLLATERAL
  const bool stream_results = compact && staged && i1 - i0 >= RING;
#endif
  if (t == 0) {
    MarketState* m = p.m;
    Walker W{m, p.acc, home, index ? p.ws : nullptr, p.bm, p.bm + TICKS / 64, unsafe, fills, fill_start, out, positions,
             m->best_bid, m->best_ask, m->free_head, m->live, k};
    W.rest_slots = rest_slots;
    W.cancel_refs = cancel_refs;
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
    W.margin_certified = margin_certified;
    W.margin_accounts = margin_accounts;
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
    W.endpoints = endpoints;
    W.funded = funded;
#endif
#else
    (void)margin_certified; (void)margin_accounts; (void)endpoints;
#endif
#if TC_COLLATERAL
    if (compact) {
#if TC_WIDE_BOOK
      W.links = p.ws->table;  // no packed opening in a wide book
#else
      W.links = opening ? p.ws->where : p.ws->table;
#endif
      W.heads = heads;
      W.tails = tails;
      if (stream_results) {
#if TC_PACKED_ENDPOINT_UPPER
        if (!Pending && opening && endpoints && bounded_endpoints)
          walk_events<true, true, true, false, true>(W, ev, reasons, i0, i1, &ring);
        else
#endif
        if (opening) walk_events<true, true, true, Pending>(W, ev, reasons, i0, i1, &ring);
        else walk_events<true, false, true>(W, ev, reasons, i0, i1, &ring);
      } else if (opening) {
        walk_events<true, true>(W, ev, reasons, i0, i1, staged ? &ring : nullptr);
      } else {
        walk_events<true>(W, ev, reasons, i0, i1, staged ? &ring : nullptr);
      }
    } else
#endif
      walk_events(W, ev, reasons, i0, i1, staged ? &ring : nullptr);
    m->best_bid = W.best_bid;
    m->best_ask = W.best_ask;
    m->free_head = W.free_head;
    m->live = W.live;
    if (i1 > i0) m->executed = positions[i1 - 1];
    k_after = W.k;
  } else if (staged && t / 32 == 1) {
#if TC_COLLATERAL
    if (stream_results)
      stage_events<true, Pending>(ring, ev, reasons, positions, i0, i1 - i0, out, fill_start, cancel_refs, opening,
                         endpoints ? margin_accounts : nullptr);
    else
#endif
      stage_events(ring, ev, reasons, positions, i0, i1 - i0);
  }
  __syncthreads();
#if TC_COLLATERAL
  if (compact) {
    for (uint32_t slot = t; slot < ORDERS; slot += blockDim.x) {
      auto& order = p.m->orders[slot];
      order.next = unpack_link(opening ? p.ws->where[slot] : p.ws->table[slot]);
      if (!opening) order.prev = unpack_link(p.ws->table[ORDERS + slot]);
    }
    for (uint32_t row = t; row < 2 * TICKS; row += blockDim.x) {
      auto& level = p.m->levels[row / TICKS][row % TICKS];
      level.head = unpack_link(heads[row]);
      level.tail = unpack_link(tails[row]);
    }
    __syncthreads();
  }
#endif
  return k_after;
}

#if TC_CONTESTED_ON
enum class WindowPlan { adaptive, capacity, whole };

// ih_step's adaptive step on the runtime's window, over the whole group. Entered only for
// a window with no account near the overflow bound. Returns the fill count.
template<uint32_t Tile>
static __device__ __noinline__ uint32_t adaptive(MarketState* home, const TxVector* trades, const uint64_t* positions,
                                                 uint32_t n, FillRecord* fills, Outcome* out, uint32_t* fill_start,
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
                                                 Work<Tile>* w, uint32_t blk, uint32_t nblk, uint32_t nmin,
                                                 const BookJump* map_end = nullptr, const uint32_t* map_owner = nullptr,
                                                 WindowPlan plan = WindowPlan::adaptive) {
#else
                                                 Work<Tile>* w, uint32_t blk, uint32_t nblk, uint32_t nmin,
                                                 WindowPlan plan = WindowPlan::adaptive) {
#endif
  using namespace ip;
  __shared__ Sh sh;
  const uint32_t t = threadIdx.x;
  Ctx c;
  c.m = home; c.ev = trades; c.reasons = w->reasons; c.positions = positions; c.n = n; c.base = 0; c.fills = fills;
  c.sh = &sh; c.blk = blk; c.nblk = nblk; c.gt = blk * blockDim.x + t; c.G = nblk * blockDim.x;
  c.ork = 0; c.vmax = ~0u; c.vx = 0;
#if TC_COLLATERAL
  // P4.11: the admission check's scratch
  c.co = &w->co; c.co_refused = NONE;
  if (c.gt == 0) { w->co.eff = w->co_eff; w->co.livepre = w->co_live; w->co.cap = sizeof(w->co_eff) / sizeof(CoEff);
                 w->co.invalid = w->co.retried = w->co.checked = 0; }
#if TC_CO_PREFIX_SCAN
  if (c.gt == 0) {
    w->co.order[0] = w->co_order[0];
    w->co.order[1] = w->co_order[1];
    w->co.prefix = w->co_prefix;
  }
#endif
#endif
  carve(&c.v, w->view, Tile, ORDERS + Tile);
  View& v = c.v;
  const uint32_t gt = c.gt;
  unsigned long long* st64 = w->stats;
  volatile uint32_t* kword = &w->words[2];
  if (gt == 0) { v.sync[4] = 0; v.sync[5] = 0; *kword = 0; }
#if TC_CO_CAPACITY_TILES
  if (plan == WindowPlan::capacity) {
    gsync(c);
    uint32_t ft=0;
    return ip_core(c,out,fill_start,0,0,reinterpret_cast<uint64_t*>(st64),ft,true) ? ft : NONE;
  }
#endif
#if TC_COLLATERAL && TC_INDEX_PAR
  if (plan == WindowPlan::whole) {
    gsync(c);
    bool has_cash = false;
    for (uint32_t i = gt; i < n; i += c.G)
      if (w->reasons[i] == OK && trades[i].op != OP_LIMIT && trades[i].op != OP_CANCEL) has_cash = true;
    if (gor(c, has_cash) || est_visits(c) > EST_MAX) return NONE;
    c.vmax = 8;
    uint32_t ft = 0;
    // A failed funded plan has only written scratch and tentative fill
    // records. The serial lane rewrites outputs from the same opening book.
    return ip_core(c, out, fill_start, 0, SEG_RMAX, reinterpret_cast<uint64_t*>(st64), ft) ? ft : NONE;
  }
#endif
  TC_ENGINE_DIAG_AT(d0);
  // the opening book's index in global memory (classify reads it from every block)
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
  const unsigned long long i0_ = diag_now();
#endif
  index_clear(&w->index, gt, c.G);
  gsync(c);
  if (map_end) index_insert_slots(home, &w->index, map_end, map_owner, gt, c.G);
  else index_insert_levels(home, &w->index, gt, c.G);
  gsync(c);
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
  if (gt == 0) w->diag[11] += diag_now() - i0_;
#endif
#else
  index_clear(&w->index, gt, c.G);
  gsync(c);
  index_insert_levels(home, &w->index, gt, c.G);
  gsync(c);
#endif
  const uint32_t NS = classify(c, &w->index, nmin < n ? nmin : n);
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if (gt == 0) w->diag[DIAG_CLASSIFY] += diag_now() - d0;
#endif
  Place p{};
  if (blk == 0) {
    p = place_of(home, &w->index, w->bitmap);
    // the walking block's own copy: the image, the bitmap, the index (rebuilt: cheap
    // beside a classified window, and independent of where it lives)
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
    serial_setup(p, home, true, map_end, map_owner, &w->diag[11]);
#else
    serial_setup(p, home, true, map_end, map_owner);
#endif
#else
    serial_setup(p, home, true);
#endif
  }
  uint32_t x = 0, k = 0;
  for (uint32_t sg = 0; sg < NS; ++sg) {
#if TC_COLLATERAL
    const uint32_t a = __ldcg(&v.segs[2 * sg]), b0_ = __ldcg(&v.segs[2 * sg + 1]);
#else
    const uint32_t a = __ldcg(&v.segs[2 * sg]), b = __ldcg(&v.segs[2 * sg + 1]);
#endif
    TC_ENGINE_DIAG_AT(d1);
    if (blk == 0) {
      uint32_t kk = serial_range(p, home, trades, w->reasons, positions, out, fills, fill_start, x, a, k, false, true);
      if (t == 0) *kword = kk;
      serial_store(p, home);
    }
    gsync(c);
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
    if (gt == 0) { w->diag[DIAG_SERIAL] += diag_now() - d1; w->diag[DIAG_SERIAL_EVENTS] += a - x; }
    TC_ENGINE_DIAG_AT(d2);
#endif
    k = *kword;
    Ctx sub = c;
    sub.base = a;
#if TC_COLLATERAL
    // P4.11: a deposit or withdrawal is not a contested-lane event: the segment ends before the first
    uint32_t b = b0_;
    {
      volatile uint32_t* cut = &w->words[6];
      if (gt == 0) *cut = b;
      gsync(c);
      for (uint32_t i = a + gt; i < b; i += c.G) {
        const uint8_t op = trades[i].op;
        if (w->reasons[i] == OK && op != OP_LIMIT && op != OP_CANCEL) atomicMin(const_cast<uint32_t*>(cut), i);
      }
      gsync(c);
      b = *cut;
      gsync(c);
    }
#endif
    sub.n = b - a;
    sub.vmax = 8;  // ih_step b18: at most 8 level visits in each guessing round (scheduling only)
    sub.fills = fills + k;
    uint32_t FT = 0;
    if (gt == 0) w->words[4]++;
    bool ok = false;
    const uint32_t ev_est = est_visits(sub);  // ih_step b20 (scheduling only)
#if TC_COLLATERAL
    if (b - a >= 2 && ev_est <= EST_MAX) {
      sub.vx = 0; sub.co_refused = NONE;
      ok = ip_core(sub, out, fill_start, k, SEG_RMAX, reinterpret_cast<uint64_t*>(st64), FT);
      // P4.11: a limit co_admits refuses: the segment is cut there and tried again (its events
      // before the refusal are those of the speculation: all admitted); the rest is walked.
      const uint32_t r = sub.co_refused;
#ifndef TC_CO_BREAK_NO_RETRY
      if (!ok && r != NONE && r >= 2) {
        if (gt == 0) w->co.retried++;
        sub.n = r; sub.vx = 0; sub.co_refused = NONE;
        ok = ip_core(sub, out, fill_start, k, SEG_RMAX, reinterpret_cast<uint64_t*>(st64), FT);
        if (ok) b = a + r;
      }
#endif
    }
#else
    if (ev_est <= EST_MAX) {
      sub.vx = 0;
      ok = ip_core(sub, out, fill_start, k, SEG_RMAX, reinterpret_cast<uint64_t*>(st64), FT);
    }
#endif
    c.ork = sub.ork;
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
    if (gt == 0) { w->diag[DIAG_CONTESTED] += diag_now() - d2; if (ok) w->diag[DIAG_CONV_EVENTS] += b - a; }
#endif
    if (ok) {
      k += FT;
      if (gt == 0) w->words[3]++;
      if (blk == 0) {
        if (t == 0) *kword = k;
        serial_setup(p, home, true);  // the image back in, the index and bitmap of the new book
      }
      x = b;
    } else {
      x = a;  // walked with the next stretch
    }
  }
  TC_ENGINE_DIAG_AT(d3);
  if (blk == 0) {
    k = serial_range(p, home, trades, w->reasons, positions, out, fills, fill_start, x, n, *kword, false, true);
    serial_store(p, home);
    if (t == 0) *kword = k;
  }
  gsync(c);
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if (gt == 0) { w->diag[DIAG_SERIAL] += diag_now() - d3; w->diag[DIAG_SERIAL_EVENTS] += n - x; }
  TC_ENGINE_DIAG_AT(d4);
#endif
#if !TC_COLLATERAL
  scratch_par(c, home, out, fill_start, fills);
  gsync(c);
#else
  // P4.11 counts (diagnostics only): segments whose speculation a refusal invalidated, retries
  if (gt == 0) { w->words[5] = uint32_t(w->co.invalid); w->words[7] = uint32_t(w->co.retried); }
#endif
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if (gt == 0) w->diag[DIAG_SCRATCH] += diag_now() - d4;
#endif
  return *kword;
}
#endif

#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
#include "post_certified.cuh"
#endif
#if TC_CO_SERIAL_MARGIN_BOUND
#ifndef TC_BREAK_CO_NET_SIDES
// Every fill consumes a submitted lot. An opening order can release its
// reservation too, so include opening quantity in the bound on margin growth.
template<uint32_t Tile, class Group>
static __device__ __noinline__ EndpointBalance* prepare_endpoints(const MarketState& m, const TxVector* trades,
    uint32_t n, Work<Tile>& w, Group group, bool pack_funding, const uint8_t* skip_accounts=nullptr, uint32_t skip_pool=NIL) {
  const uint32_t rank = group.rank();
  if (blockDim.x % 32) return nullptr;
#if TC_MARKET_ACCOUNTS > 1024
  constexpr unsigned funded_words = (ACCOUNTS + 31) / 32;
  if (pack_funding)
    for (unsigned i = rank; i < 2 * funded_words; i += group.size()) routed_funded_global[i] = 0;
#endif
  unsigned long long lots = 0;
  bool unsupported = false;
  for (uint32_t i = rank; i < n; i += group.size()) {
    if (w.reasons[i] != OK) continue;
    if (trades[i].op == OP_LIMIT) lots += trades[i].qty;
    else unsupported |= trades[i].op != OP_CANCEL;
  }
  if (__any_sync(0xffffffffu, unsupported) && (threadIdx.x & 31) == 0) atomicOr(&w.endpoint_unsupported, 1u);
  for (uint32_t stride = 16; stride; stride >>= 1) lots += __shfl_down_sync(0xffffffffu, lots, stride);
  if ((threadIdx.x & 31) == 0 && lots) atomicAdd(&w.endpoint_lots, lots);
  group.sync();
  if (*reinterpret_cast<volatile uint32_t*>(&w.endpoint_unsupported)) return nullptr;
  const __int128 submitted = w.endpoint_lots, cash = submitted * CO_TOP * market_k(m);
  bool unsafe = false;
#if TC_PACKED_ENDPOINT_UPPER
  bool too_wide = false;
#endif
  auto check_account = [&](uint32_t a) {
    if (skip_accounts && (skip_accounts[a] || a == skip_pool)) return;
    const unsigned flags=co_prepare_endpoint(m,a,submitted,cash,w.endpoints[a]);
    unsafe |= (flags & 1u)!=0;
#if TC_PACKED_ENDPOINT_UPPER
    too_wide |= (flags & 2u)!=0;
#endif
  };
  const uint32_t* active = nullptr;
  uint32_t span = ACCOUNTS;
#if TC_MARKET_ACCOUNTS > 1024
  active = w.active_accounts;
  span = min(w.active_count, Tile + ORDERS);
#endif
#if TC_RANGES
  if (skip_accounts) { active=w.rg.active; span=w.rg.nactive; }
#endif
  for (uint32_t idx=rank; idx<span; idx+=group.size()) {
    const uint32_t a=active ? active[idx] : idx;
    check_account(a);
#if TC_MARKET_ACCOUNTS > 1024
    if (pack_funding) {
      const unsigned mask = w.margin_accounts[a], bit = 1u << (a % 32);
      if (mask & 1) atomicOr(&routed_funded_global[a / 32], bit);
      if (mask & 2) atomicOr(&routed_funded_global[funded_words + a / 32], bit);
    }
#endif
  }
  if (__any_sync(0xffffffffu, unsafe) && (threadIdx.x & 31) == 0) atomicOr(&w.endpoint_unsafe, 1u);
#if TC_PACKED_ENDPOINT_UPPER
  if (__any_sync(0xffffffffu, too_wide) && (threadIdx.x & 31) == 0) atomicOr(&w.endpoint_unsafe, 2u);
#endif
  group.sync();
#if TC_PACKED_ENDPOINT_LOCAL_WIDTH && TC_PACKED_ENDPOINT_UPPER && TC_CONTESTED_ON && TC_CO_PREFIX_SCAN
  // A wide quantity on one account can spoil the market-wide packing test.
  // The ordinary signed-arithmetic guard stays authoritative for every account.
  if constexpr (ACCOUNTS > 1024 || sizeof(w.co_order[0])/sizeof(uint64_t) >= ACCOUNTS) {
    if (!skip_accounts && *reinterpret_cast<volatile uint32_t*>(&w.endpoint_unsafe)==2u) {
      // serial_margin_bound has finished with both the large-roster bid
      // totals and the small-roster contested order buffer.
#if TC_MARKET_ACCOUNTS > 1024
      auto* quantity = reinterpret_cast<unsigned long long*>(w.margin_bids);
#else
      auto* quantity = reinterpret_cast<unsigned long long*>(w.co_order[0]);
#endif
      const uint32_t* accounts = nullptr;
      uint32_t span = ACCOUNTS;
#if TC_MARKET_ACCOUNTS > 1024
      if (w.active_accounts_complete && w.active_count <= Tile + ORDERS) {
        accounts = w.active_accounts;
        span = w.active_count;
      }
#endif
      for (uint32_t i = rank; i < span; i += group.size()) quantity[accounts ? accounts[i] : i] = 0;
      // Do not clear the dispatch predicate while peers can still be reading it.
      group.sync();
      if (!rank) w.endpoint_unsafe=0;
      for (uint32_t i=rank; i<n; i+=group.size()) {
        if (w.reasons[i]==OK && trades[i].op==OP_LIMIT)
          atomicAdd(&quantity[trades[i].account],static_cast<unsigned long long>(trades[i].qty));
      }
      group.sync();
      bool outside=false;
      for (uint32_t i = rank; i < span; i += group.size()) {
        const uint32_t a = accounts ? accounts[i] : i;
        const auto& agg=m.agg[a];
        const __int128 own=quantity[a];
        const __int128 growth=(2*own+agg.bid_lots+agg.ask_lots)*CO_TOP;
        for (uint32_t side=0; side<2; ++side) {
          const __int128 opposite=side==BID ? agg.ask_lots : agg.bid_lots;
          const __int128 opening=w.endpoints[a].room[side];
          if (w.margin_accounts[a]&(1u<<side)) {
            // The existing preparation still forms this never-used word.
            outside |= (opposite<<ENDPOINT_ROOM_BITS)+opening>INT64_MAX;
          } else {
            outside |= opposite+own>ENDPOINT_UPPER_MAX || opening+growth>ENDPOINT_ROOM_MASK;
          }
        }
      }
      if (__any_sync(0xffffffffu,outside) && (threadIdx.x&31)==0) atomicOr(&w.endpoint_unsafe,2u);
      group.sync();
    }
  }
#endif
  return (*reinterpret_cast<volatile uint32_t*>(&w.endpoint_unsafe) & 1u) ? nullptr : w.endpoints;
}
#endif

// Counts by process: certified windows / events, windows / events retaining scalar preflight.
__device__ unsigned long long tc_co_serial_margin_counts[4];
extern "C" __global__ void tc_co_serial_margin_read(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x)
    for (unsigned j = 0; j < 4; ++j) out[j] = tc_co_serial_margin_counts[j];
}

template<uint32_t Tile, class Group>
static __device__ __noinline__ bool serial_margin_bound(MarketState* m, const TxVector* trades, uint32_t n,
                                                        Work<Tile>& w, Group group) {
  bool covered = false;
  if constexpr (Tile >= CONTESTED_MIN_TILE) {
    if (!group.rank()) {
      w.margin_failed[0] = 0;
      if constexpr (ACCOUNTS > 1024) {
        w.active_count = 0;
        w.active_accounts_complete = 1;
        ++w.active_epoch;
      }
    }
    if constexpr (ACCOUNTS > 1024) {
      group.sync();
      uint32_t epoch = w.active_epoch;
      if (!epoch) {
        for (uint32_t a = group.rank(); a < ACCOUNTS; a += group.size()) w.active_stamp[a] = 0;
        group.sync();
        if (!group.rank()) w.active_epoch = 1;
        group.sync();
        epoch = 1;
      }
      bool incomplete = false;
      auto add_active = [&](uint32_t a) {
        if (a >= ACCOUNTS) incomplete = true;
        if (a < ACCOUNTS && atomicExch(&w.active_stamp[a], epoch) != epoch) {
          const uint32_t slot = atomicAdd(&w.active_count, 1u);
          if (slot < Tile + ORDERS) w.active_accounts[slot] = a;
          else incomplete = true;
        }
      };
      for (uint32_t i = group.rank(); i < n; i += group.size()) {
        if (w.reasons[i] == OK) add_active(trades[i].account);
        else incomplete = true;
      }
      for (uint32_t s = group.rank(); s < ORDERS; s += group.size())
        if (m->orders[s].remaining) add_active(m->orders[s].account);
      if (incomplete) atomicExch(&w.active_accounts_complete, 0u);
      group.sync();
      const uint32_t nactive = w.active_count <= Tile + ORDERS ? w.active_count : Tile + ORDERS;
      covered = ip::co_margin_proves<true>(m, n, group.rank(), group.size(), w.margin_bids, w.margin_asks,
          [&](uint32_t i) { return w.reasons[i] == OK ? ip::load_ev(trades + i) : ip::Ev{}; },
          [&]() { group.sync(); }, [&](bool tight) {
            auto* failure = &w.margin_failed[0];
            if (tight) atomicOr(failure, 1ull);
            group.sync();
            return *reinterpret_cast<volatile unsigned long long*>(failure) != 0;
          }, w.margin_accounts, w.active_accounts, nactive);
    } else {
      covered = ip::co_margin_proves<true>(m, n, group.rank(), group.size(), w.co_order[0], w.co_order[1],
          [&](uint32_t i) { return w.reasons[i] == OK ? ip::load_ev(trades + i) : ip::Ev{}; },
          [&]() { group.sync(); }, [&](bool tight) {
            auto* failure = &w.margin_failed[0];
            if (tight) atomicOr(failure, 1ull);
            group.sync();
            return *reinterpret_cast<volatile unsigned long long*>(failure) != 0;
          }, w.margin_accounts);
    }
  }
  if (!group.rank()) {
    unsigned offset = covered ? 0 : 2;
    atomicAdd(&tc_co_serial_margin_counts[offset], 1ull);
    atomicAdd(&tc_co_serial_margin_counts[offset + 1], (unsigned long long)n);
  }
  return covered;
}
#endif

#if TC_ENGINE_BRANCH_TIMING
// Compare the two sides of the existing grid join. In the replay engine the
// other CTAs can check signatures while block zero walks the market.
__device__ unsigned long long branch_timing[6];
TC_FN unsigned long long branch_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now;
}
extern "C" __global__ void tc_engine_branch_timing(uint64_t* out) {
  if (!blockIdx.x && threadIdx.x < 6) out[threadIdx.x] = branch_timing[threadIdx.x];
}
#endif

#if TC_RANGES
__device__ unsigned long long tc_rg_paths[40];
#endif

// The window: `count` trades of one market, in stream order, at positions[i]. Every lane
// of the group enters. On return (after the group's barrier) out, fills, fill_start and
// fill_count are complete and the market is tc's.
template<uint32_t Tile, typename Group, typename IdleWork = parallel::NoIdleWork>
__device__ __noinline__ void window(MarketState* m, const TxVector* trades, const uint64_t* positions, uint32_t count,
                                    FillRecord* fills, Outcome* out, uint32_t* fill_start, uint32_t* fill_count,
                                    Work<Tile>* w, Group group, Options opt = {}, IdleWork idle = {}) {
  const uint32_t nblk = nblk_of(group), blk = blk_of(group);
  if (!group.rank()) {
#if TC_CO_SERIAL_MARGIN_BOUND && TC_MARKET_ACCOUNTS > 1024
    w->active_accounts_complete = 0;  // Early-return engine paths never publish a list.
#endif
    for (auto& x : w->words) x = 0;
#if TC_RANGES
    w->rg.needed = m->ranged_resting != 0;
#endif
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
    w->endpoint_lots = 0;
    w->endpoint_unsupported = w->endpoint_unsafe = 0;
#endif
#if TC_ENGINE_BRANCH_TIMING
    w->ordered_done = w->other_done = 0;
#endif
#if TC_CO_CAPACITY_TILES && TC_PACKED_CAPACITY_SHAPE
    w->capacity_shape_bits = 0;
#endif
    for (auto& x : w->stats) x = 0;
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
    for (auto& x : w->diag) x = 0;
#endif
  }
  group.sync();
  TC_ENGINE_DIAG_AT(v0);
#if TC_CO_CAPACITY_TILES && TC_PACKED_CAPACITY_SHAPE
  // The FIFO capacity scan only accepts contiguous trades against one opening
  // side, with cancels targeting a limit created earlier in this range.
  const bool capacity_shape = !opt.lane && opt.map_end && count >= INDEX_MIN && count <= capacity::WIDTH &&
      blockDim.x % 32 == 0 && nblk <= 1024
#if TC_CO_BILATERAL_TICK
      && !ip::bilateral::mode
#endif
      ;
  const uint64_t first = capacity_shape ? positions[0] : 0;
  uint32_t shape = 0;
#endif
#if TC_INDEX_PAR
  uint32_t cancel_flags = 0;
#endif
#if TC_RANGES
  bool saw_range = false;
#endif
  for (uint32_t i = group.rank(); i < count; i += group.size()) {
    const TxVector& row = trades[i];
    uint8_t reason = validate(m, &row);
#if defined(TC_S5A_WALK_SLOTS) && TC_S5A_WALK_SLOTS && TC_MAKER_SLOTS
    reason = parallel::walk_slot_reason(&row, reason);
#endif
    w->reasons[i] = reason;
#if TC_RANGES
    if (rg_needs_accounting(*m,row,reason)) saw_range = true;
#endif
    if (count >= opt.index_min) w->rest_slots[i] = 0;
#if TC_INDEX_PAR
    w->cancel_refs[i] = NIL;
    if (row.op == OP_CANCEL) {
      cancel_flags |= 4u;
      if (reason == OK && row.target && row.target < positions[0]) cancel_flags |= 2u;
    }
#endif
#if TC_CO_CAPACITY_TILES && TC_PACKED_CAPACITY_SHAPE
    if (capacity_shape) {
      constexpr uint32_t ineligible = 4;
      if (!first || first > UINT64_MAX - count || reason != OK || positions[i] != first + i ||
          (row.op != OP_LIMIT && row.op != OP_CANCEL)) {
        shape |= ineligible;
      } else if (row.op == OP_CANCEL) {
#if TC_CO_CAPACITY_PREVIEW
        const uint32_t earliest = 0;
#else
        const uint32_t earliest = (i / capacity::TILE) * capacity::TILE;
#endif
        if (row.target < first+earliest || row.target >= first+i || trades[row.target-first].op != OP_LIMIT)
          shape |= ineligible;
      } else {
        const uint32_t best = row.side == BID ? m->best_ask : m->best_bid;
        if (best != NIL && (row.side == BID ? row.price >= best : row.price <= best))
          shape |= 1u << (row.side ^ 1);
      }
    }
#endif
  }
#if TC_RANGES
  if (saw_range) atomicOr(&w->rg.needed,1u);
#endif
#if TC_INDEX_PAR
  const unsigned warp = __activemask();
  cancel_flags = __reduce_or_sync(warp, cancel_flags);
  if (cancel_flags && int(threadIdx.x % 32) == __ffs(warp) - 1) atomicOr(&w->words[0], cancel_flags);
#endif
#if TC_CO_CAPACITY_TILES && TC_PACKED_CAPACITY_SHAPE
  if (capacity_shape) {
    const uint32_t result = __reduce_or_sync(0xffffffffu, shape);
    if (!(threadIdx.x & 31) && result) atomicOr(&w->capacity_shape_bits, result);
  }
#endif
#if !TC_COLLATERAL
  {
    // bp_walk's step bound: no account within count * 2^42 of the i64 bounds, so no
    // preflight can refuse anything in this window (the preflight is then skipped and its
    // scratch rebuilt); otherwise every limit runs tc's preflight.
    const int64_t bound = INT64_MAX - (int64_t(count) << 42);
    bool near = false;
    for (uint32_t a = group.rank(); a < ACCOUNTS; a += group.size()) {
      Balance b = m->accounts[a];
      near |= b.net_lots > bound || b.net_lots < -bound || b.cash_ticks > bound || b.cash_ticks < -bound;
    }
#ifdef TC_ENGINE_BREAK_SAFE
    near = false;  // broken build (record, prediction E3): the bound test skipped
#endif
    if (near) atomicOr(&w->words[0], 1u);
  }
#endif
  group.sync();
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
  if (!group.rank()) w->diag[DIAG_VALIDATE] = diag_now() - v0;
#endif
  const bool unsafe = (*reinterpret_cast<volatile uint32_t*>(&w->words[0]) & 1u) != 0;
#if TC_RANGES
  auto& rw = w->rg;
  const uint32_t configured_lane = opt.lane;
  const bool range_window = rw.needed != 0;
  if (range_window) {
    rg_certify_window(m,rw,trades,w->reasons,count,w->margin_accounts,group);
    opt.lane = 1;
  } else if (!group.rank()) {
    atomicAdd(&tc_rg_paths[0],1ull);
    atomicAdd(&tc_rg_paths[1],(unsigned long long)count);
  }
#endif
  bool contested = false;
  uint32_t nmin = ~0u;
#if TC_CONTESTED_ON
  if constexpr (Tile >= CONTESTED_MIN_TILE && ACCOUNTS <= 1024) {
    // ih_step's decision (scheduling only: every path is exact). g: SMs this market may
    // use alone; the cost model's constants are the A100's (M, b7).
    const uint64_t g = opt.grant ? opt.grant : nblk;
    uint64_t nm = ~0ull;
    if (g) {
      const uint64_t F = 550000 + 3300 * (g - 1), cpe = 80 / g + 2, wcost = 650;
      nm = (125 * F) / (100 * wcost - 125 * cpe) + 1;
    }
    if (opt.lmin) nm = opt.lmin;
    const uint64_t ncls = opt.ncls ? opt.ncls : (g <= 1 ? 8192 : 16384);
    nmin = uint32_t(nm < 0xffffffffull ? nm : 0xffffffffull);
    contested = !opt.lane && !unsafe && g && count >= nm && count >= ncls && blockDim.x % 32 == 0 && blockDim.x <= 1024;
  }
#endif
#if TC_CO_CAPACITY_TILES
  if constexpr (Tile >= CONTESTED_MIN_TILE && ACCOUNTS <= 1024) {
    // ip_core's cooperative scans consume whole warps and reserve one
    // block-total slot per participating block. Other launches retain their
    // normal lane. The opening map certifies the lists used for ranking.
    bool attempt = !opt.lane && !unsafe && opt.map_end && count >= INDEX_MIN && count <= capacity::WIDTH &&
                   blockDim.x % 32 == 0 && nblk <= 1024;
#if TC_CB_TEST_AUTH_ROOT
    if (ip::tc_capacity_reference) attempt=false;
#endif
#if TC_PACKED_CAPACITY_SHAPE
    if (capacity_shape && w->capacity_shape_bits != 1 && w->capacity_shape_bits != 2) attempt=false;
#endif
    if (attempt) {
      const auto k=adaptive<Tile>(m,trades,positions,count,fills,out,fill_start,w,blk,nblk,nmin,opt.map_end,opt.map_owner,
                                  WindowPlan::capacity);
      if (k!=ip::NONE) {
        if (!group.rank()) { *fill_count=k; w->words[1]=3; }
        group.sync();
        return;
      }
    }
  }
#endif
#if TC_COLLATERAL && TC_CONTESTED_ON && TC_INDEX_PAR
  if constexpr (Tile >= CONTESTED_MIN_TILE && ACCOUNTS <= 1024) {
    const bool attempt = !contested && !opt.lane && !unsafe && count >= nmin &&
                         blockDim.x % 32 == 0 && blockDim.x <= 1024 && nblk <= 1024;
    if (attempt) {
      const auto k = adaptive<Tile>(m, trades, positions, count, fills, out, fill_start, w, blk, nblk, nmin,
                                    opt.map_end, opt.map_owner, WindowPlan::whole);
      if (k != ip::NONE) {
        if (!group.rank()) { *fill_count = k; w->words[1] = 2; }
        group.sync();
        return;
      }
    }
  }
#endif
  if (!contested) {
#if TC_RANGES
    opt.lane = configured_lane;
#endif
    const bool index = count >= opt.index_min;
    uint32_t* cancel_refs = nullptr;
#if TC_INDEX_PAR
    if (index && nblk > 1) {
      resolve_cancel_refs(m, trades, positions, count, *w, opt, group);
      cancel_refs = w->cancel_refs;
    }
#endif
    // Only the private caller supplies its freshly checked plain book. Both the
    // shared index and the contested view are free after the opening lookup.
    OpeningMaker* opening = nullptr;
    uint32_t* packed_ran = nullptr;
#if TC_COLLATERAL && TC_INDEX_PAR && TC_ENGINE_RESIDENT == 0 && !TC_MAKER_SLOTS \
    && !defined(TC_ENGINE_BREAK_POSITION) && !defined(TC_INDEX_PAR_BREAK_WHERE) && !defined(TC_BOOK_PAR_BREAK_PREV)
    if constexpr (ACCOUNTS <= 262144 && TICKS == 1024 && ORDERS <= 16383 &&
                  sizeof(w->view) >= sizeof(OpeningMaker) * ORDERS + sizeof(uint32_t)) {
      if (opt.private_plain_book && !opt.lane && opt.map_end && opt.map_owner && cancel_refs &&
          blockDim.x >= 64 && count <= 16383u - ORDERS) {
        opening = reinterpret_cast<OpeningMaker*>(w->view);
        packed_ran = reinterpret_cast<uint32_t*>(w->view + sizeof(OpeningMaker) * ORDERS);
      }
    }
#endif
    bool margin_certified = false;
    const uint8_t* margin_accounts = nullptr;
    EndpointBalance* endpoints = nullptr;
    bool rg_fallback = false;
#if TC_RANGES
    if (range_window) {
      margin_accounts = w->margin_accounts;
      margin_certified = !rw.needs_endpoints && !rw.n_uncert;
#if TC_CO_SERIAL_MARGIN_BOUND && TC_MARKET_ACCOUNTS > 1024
      if (!group.rank()) {
        w->active_count = rw.nactive;
        w->active_accounts_complete = rw.nactive <= Tile + ORDERS;
      }
      for (uint32_t j = group.rank(); j < min(rw.nactive, Tile + ORDERS); j += group.size())
        w->active_accounts[j] = rw.active[j];
      group.sync();
#endif
      if (!rw.failed && rw.needs_endpoints) {
#if TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
        endpoints = prepare_endpoints(*m, trades, count, *w, group, !rw.n_uncert && opening && count >= RING,
                                      rw.is_ranged, m->rterms.pool);
#endif
      }
      rg_fallback = rw.failed || (rw.needs_endpoints && !endpoints);
      if (rg_fallback) {
        // Cash operations can touch another account outside the book roster.
#if TC_CO_SERIAL_MARGIN_BOUND && TC_MARKET_ACCOUNTS > 1024
        if (!group.rank()) w->active_accounts_complete = 0;
#endif
        rg_prepare_exact(rw, group);
      }
      if (rw.n_uncert) opening = nullptr;
    } else {
#endif
#if TC_CO_SERIAL_MARGIN_BOUND
    margin_certified = serial_margin_bound(m, trades, count, *w, group);
    if constexpr (Tile >= CONTESTED_MIN_TILE) margin_accounts = w->margin_accounts;
#ifndef TC_BREAK_CO_NET_SIDES
    if (!margin_certified && margin_accounts)
      endpoints = prepare_endpoints(*m, trades, count, *w, group, opening && count >= RING);
#endif
#endif
#if TC_RANGES
    }
#endif
    if (!margin_certified && !endpoints) opening = nullptr;
    if (blk == 0) {
#if TC_RANGES
      if (rg_fallback) {
        if (threadIdx.x == 0) {
          rw.failed = 1;
          rg_exact_window(m, rw, trades, positions, w->reasons, count, out, fills, fill_start, fill_count);
          w->words[1] = 1;
          atomicAdd(&tc_rg_paths[12], 1ull);
          atomicAdd(&tc_rg_paths[13], (unsigned long long)count);
#if TC_CB_FOREGROUND_PROJECTION
          parallel::foreground_done(idle, 0);
#endif
        }
      } else
#endif
      {
      TC_ENGINE_DIAG_AT(s0);
      Place p = place_of(m, &w->index, w->bitmap);
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
      if (cancel_refs) {
        serial_setup(p, m, false);
#if !(TC_WIDE_BOOK && TC_ENGINE_RESIDENT == 0)
        for (uint32_t s = threadIdx.x; s < ORDERS; s += blockDim.x) p.ws->where[s] = w->index.where[s];
        __syncthreads();
#endif  // (a wide book's walking block already uses w->index itself)
      } else
#if defined(TC_INDEX_DIAG) && TC_INDEX_DIAG
      serial_setup(p, m, index, opt.map_end, opt.map_owner, &w->diag[11]);
#else
      serial_setup(p, m, index, opt.map_end, opt.map_owner);
#endif
#else
      serial_setup(p, m, index);
#endif
      TC_ENGINE_DIAG_AT(s1);
      uint32_t k;
#if TC_RANGES
      if (range_window && rw.n_uncert)
        k = serial_range_rg_hybrid(p.m, rw, m, *p.ws, p.bm, w->reasons, positions, count, out, fills, fill_start,
                                   w->rest_slots, w->cancel_refs, cancel_refs != nullptr, margin_accounts, endpoints);
      else
#endif
#if TC_PACKED_PENDING_REPLACE
      if (opening && endpoints && blockDim.x >= 64 && count >= RING && select_pending_range(trades, count))
        k = serial_range<true>(p, m, trades, w->reasons, positions, out, fills, fill_start, 0, count, 0, unsafe, index,
                                margin_certified, index ? w->rest_slots : nullptr, margin_accounts, endpoints, cancel_refs,
                                opening, packed_ran, false
#if TC_MARKET_ACCOUNTS > 1024
                                , w->active_accounts, w->active_count <= Tile + ORDERS ? w->active_count : Tile + ORDERS
#endif
                                );
      else
#endif
        k = serial_range<false>(p, m, trades, w->reasons, positions, out, fills, fill_start, 0, count, 0, unsafe, index,
                                margin_certified, index ? w->rest_slots : nullptr, margin_accounts, endpoints, cancel_refs,
                                opening, packed_ran
#if TC_PACKED_ENDPOINT_UPPER && TC_CO_SERIAL_MARGIN_BOUND && !defined(TC_BREAK_CO_NET_SIDES)
                                , endpoints && !(w->endpoint_unsafe & 2u)
#if TC_RANGES
                                  && !range_window
#endif
#else
                                , false
#endif
#if TC_MARKET_ACCOUNTS > 1024
                                , w->active_accounts, w->active_count <= Tile + ORDERS ? w->active_count : Tile + ORDERS
#endif
                                );
      TC_ENGINE_DIAG_AT(s2);
      serial_store(p, m);
#if !TC_COLLATERAL
#ifndef TC_ENGINE_BREAK_SCRATCH
      if (!unsafe && count)
        rebuild_scratch(m, trades, w->reasons, out, fill_start, fills, count, reinterpret_cast<uint8_t*>(p.ws));
#endif
#endif
      if (threadIdx.x == 0) {
        *fill_count = k; w->words[1] = 1;
#if TC_CB_FOREGROUND_PROJECTION
        parallel::foreground_done(idle, 0);
#endif
      }
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
      __syncthreads();
      if (threadIdx.x == 0) {
        w->diag[DIAG_SETUP] = s1 - s0; w->diag[DIAG_WALK] = s2 - s1; w->diag[DIAG_STORE] = diag_now() - s2;
        w->diag[DIAG_SERIAL_EVENTS] = count; w->diag[DIAG_INDEX] = index;
      }
#endif
      }
    } else {
      // Block zero owns the ordered walk. Independent work may use the other
      // resident blocks until the grid rejoins for the event leaves.
      idle(group.rank() - blockDim.x, group.size() - blockDim.x);
    }
#if TC_ENGINE_BRANCH_TIMING
    __syncthreads();
    if (!threadIdx.x) {
      const auto now = branch_clock();
      if (blk == 0) w->ordered_done = now;
      else atomicMax(&w->other_done, now);
    }
#endif
    group.sync();
    if (rg_fallback) return;
#if TC_ENGINE_BRANCH_TIMING
    if (!group.rank() && nblk > 1) {
      const auto ordered = w->ordered_done, other = w->other_done;
      atomicAdd(&branch_timing[0], 1ull);
      atomicAdd(&branch_timing[1], static_cast<unsigned long long>(count));
      const uint32_t offset = ordered >= other ? 2 : 4;
      atomicAdd(&branch_timing[offset], 1ull);
      atomicAdd(&branch_timing[offset+1], ordered >= other ? ordered - other : other - ordered);
    }
#endif
    if (opening && *packed_ran) {
      // No leaf or collateral reader has run. Each lane expands distinct fill
      // rows from immutable opening descriptors or the admitted event tape.
      for (uint32_t j = group.rank(); j < *fill_count; j += group.size()) {
        const uint64_t record = fills[j].maker_position;
        const uint32_t origin = uint32_t(record >> 32), qty = uint32_t(record);
        if (origin < ORDERS) {
          const auto maker = opening[origin];
          fills[j] = {maker.position, maker.account, maker.price, qty, 0};
        } else {
          const uint32_t i = origin - ORDERS;
          fills[j] = {positions[i], trades[i].account, trades[i].price, qty, 0};
        }
      }
      group.sync();
    }
#if TC_CO_SERIAL_MARGIN_BOUND || TC_RANGES
    if (margin_accounts) {
      post_certified(*m, trades, out, fills, fill_start, count, (endpoints
#if TC_RANGES
          || (range_window && rw.n_uncert)
#endif
          ) ? nullptr : margin_accounts, group);
      group.sync();
    }
#endif
#if TC_RANGES
    if (range_window) {
      post_certified_ranges(m, rw, trades, positions, count, out, fills, fill_start, *fill_count, group);
      if (!group.rank()) {
        const unsigned path = rw.n_uncert ? 8 : 6;
        atomicAdd(&tc_rg_paths[path], 1ull);
        atomicAdd(&tc_rg_paths[path + 1], (unsigned long long)count);
      }
    }
#endif
    return;
  }
#if TC_CONTESTED_ON
  if constexpr (Tile >= CONTESTED_MIN_TILE && ACCOUNTS <= 1024) {
#if defined(TC_INDEX_PAR) && TC_INDEX_PAR
    uint32_t k = adaptive<Tile>(m, trades, positions, count, fills, out, fill_start, w, blk, nblk, nmin, opt.map_end, opt.map_owner);
#else
    uint32_t k = adaptive<Tile>(m, trades, positions, count, fills, out, fill_start, w, blk, nblk, nmin);
#endif
    if (!group.rank()) { *fill_count = k; w->words[1] = 2; }
  }
#endif
  group.sync();
}

}  // namespace tc::engine
