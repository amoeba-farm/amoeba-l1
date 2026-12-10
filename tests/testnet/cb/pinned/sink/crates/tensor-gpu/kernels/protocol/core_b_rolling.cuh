#pragma once
#include "core_b_rolling_tree.cuh"
#if TC_CB_DIRECT_ROLL_CUTS
#include "core_b_tree_tiles.cuh"
#endif

#ifndef TC_CB_ROLL_STRIDE
#define TC_CB_ROLL_STRIDE 4096
#endif

namespace tc::consensus::coreb {

constexpr uint64_t ROLL_STRIDE = TC_CB_ROLL_STRIDE;
static_assert(ROLL_STRIDE && !(ROLL_STRIDE & (ROLL_STRIDE - 1)), "rolling stride must be a power of two");

constexpr uint64_t ROLL_MIN_STRIDE = 64;
constexpr uint32_t ROLL_READY = 256;
__device__ uint32_t selected_roll_stride = ROLL_STRIDE;

extern "C" __global__ void tc_live_rolling_cut_stride(uint32_t stride, uint32_t* actual) {
  if (threadIdx.x || blockIdx.x) return;
  if (stride >= ROLL_MIN_STRIDE && !(stride & (stride - 1))) selected_roll_stride = stride;
  *actual = selected_roll_stride;
}
struct RollingReady {
  uint64_t next;
  RollingPrefix prefixes[ROLL_READY];
};
__device__ RollingReady tc_rolling_ready[batch::WIRE_IDS];

struct RollingFrontier {
  merkle::Transcript tree;
  uint64_t applied;
  uint8_t anchor[32];
};

#if TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE)
struct RollingWitnessRecord {
  uint64_t backlog_index;
  uint32_t admission;
  uint8_t receipt[32];
};
struct RollingWitnessSource {
  RollingWitnessRecord* records;
  uint64_t capacity, published;
  uint32_t validator;
};
__device__ RollingWitnessSource tc_rolling_witness;

// The fixture has two accounts with four sessions each. This is a lookup
// hint for the client's original signed request, whose exact bytes are
// independently checked by recomputing the certified rolling root.
TC_FN uint64_t rolling_backlog_index(const auth::Request& request) {
  if (request.length < auth::HEADER_BYTES) return UINT64_MAX;
  const uint32_t kind = auth::read32(request.bytes + 64);
  const uint32_t account = auth::read32(request.bytes + 72);
  const uint64_t nonce = auth::read64(request.bytes + 80);
  const uint64_t session = auth::read64(request.bytes + 88);
  if (account >= 2 || session >= 4) return UINT64_MAX;
  if (kind == auth::GRANT && nonce == session) return account * 4 + session;
  if (kind == auth::TRADE && nonce < UINT64_MAX / 8 - 1) return 8 + nonce * 8 + account * 4 + session;
  return UINT64_MAX;
}
#endif

#if TC_WORM_VM
// The market's executed count after an applied event: its last position. A v2 tick's n placed orders rest inside its
// own event at P + 1 .. P + n (worm/worm_vm_auth.cuh, core_b_exec/walk.cuh; n is its row's rested), so a node whose
// last applied event is a TICK has executed P + n, not P (9 Dec card run: the frontier was refused, sink error 6).
template<typename R> TC_FN uint64_t rolling_event_end(const R& r) {
  return r.position + (r.kind == auth::WORM_TICK ? uint64_t(r.trade.rested) : 0);
}
#endif

__device__ RollingFrontier tc_rolling_frontier[batch::WIRE_IDS];
__device__ uint64_t tc_rolling_produced[batch::WIRE_IDS], tc_rolling_unavailable[batch::WIRE_IDS];

template<uint32_t H> struct RollingJob {
  static constexpr uint32_t SLOTS = uint32_t(H / ROLL_MIN_STRIDE) + 2;
  RollingRange<H> range;
  RollingFrontier next;
  RollingPrefix ready[SLOTS];
  uint32_t valid, count;
#if TC_CB_CHAIN_CUT_WORKERS
  uint64_t cross_ready, interval_applied[SLOTS];
  uint8_t cross_root[merkle::PEAKS][32];
  merkle::Transcript cross_state[merkle::PEAKS];
#endif
};

#if TC_CB_CHAIN_CUT_WORKERS
__device__ bool parallel_rolling_cuts;
__device__ uint64_t rolling_cut_measure[3];

extern "C" __global__ void tc_live_parallel_rolling_cuts() {
  if (!threadIdx.x && !blockIdx.x) parallel_rolling_cuts = true;
}
extern "C" __global__ void tc_live_rolling_cut_measure(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  for (uint32_t i = 0; i < 3; ++i) out[i] = rolling_cut_measure[i];
}
TC_FN uint64_t cut_now() {
  uint64_t stamp;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp));
  return stamp;
}

#if TC_CB_DIRECT_ROLL_CUTS
// A completed node straddling begin starts at the first binary carry of
// begin. At each higher level exactly one child straddles begin and the
// sibling is either a frozen opening peak or an aligned node of this range.
template<typename J> TC_FN void rolling_direct_cross(J& job, const RollingFrontier& opening,
                                                     uint64_t begin, uint32_t height) {
  const uint32_t low = __ffsll(begin) - 1;
  auto* carry = job.cross_root[height];
  tree_tiles::hash_pair(opening.tree.peaks[low], job.range.block(begin, begin >> low, low), carry);
  for (uint32_t child = low + 1; child < height; ++child) {
    const uint64_t index = begin >> child;
    if (index & 1) tree_tiles::hash_pair(opening.tree.peaks[child], carry, carry);
    else tree_tiles::hash_pair(carry, job.range.block(begin, index + 1, child), carry);
  }
}
#endif

template<typename J> TC_FN bool rolling_index_cut(J& job, const RollingFrontier& opening,
                                                uint64_t begin, uint64_t end,
                                                uint32_t i, uint32_t cuts) {
  auto& prefix = job.ready[i];
  bool started = false;
  const bool final = i + 1 == cuts;
#if !TC_CB_DIRECT_ROLL_CUTS
  if (final) for (uint32_t h = 0; h < merkle::PEAKS; ++h) {
    if (!(end & (uint64_t(1) << h))) for (auto& b : job.next.tree.peaks[h]) b = 0;
  }
#endif
  for (uint64_t active = end; active; active &= active - 1) {
    const uint32_t h = __ffsll(active) - 1;
    const uint64_t width = uint64_t(1) << h;
    const uint64_t lo = h == 63 ? 0 : end & ~((width << 1) - 1);
    const uint64_t hi = lo + width;
    const uint8_t* peak;
    if (hi <= begin) {
      const uint64_t old_begin = h == 63 ? 0 : begin & ~((width << 1) - 1);
      if (!(begin & width) || old_begin != lo) return false;
      peak = opening.tree.peaks[h];
    } else if (lo >= begin) {
      peak = job.range.block(begin, lo >> h, h);
    } else {
      if (!(job.cross_ready & width)) return false;
      peak = job.cross_root[h];
    }
    if (final) merkle::copy32(job.next.tree.peaks[h], peak);
    if (started)
#if TC_CB_DIRECT_ROLL_CUTS
      tree_tiles::hash_pair(peak, prefix.root, prefix.root);
#else
      merkle::node_hash(peak, prefix.root, prefix.root);
#endif
    else { merkle::copy32(prefix.root, peak); started = true; }
  }
  if (!started) merkle::empty_hash(prefix.root);
  if (final) job.next.tree.size = end;
  return true;
}

template<typename J, typename W, typename X, typename G>
__device__ __noinline__ void rolling_make_independent(J& job, const RollingFrontier& opening,
                                                     const W* w, const X& x, G g,
                                                     uint64_t begin, uint64_t end) {
  const uint64_t stride = selected_roll_stride;
  const uint64_t stride_left = stride - (begin & (stride - 1));
  const uint64_t first = begin + (stride_left < end - begin ? stride_left : end - begin);
  const uint32_t cuts = begin == end ? 0 : 1 + uint32_t((end - first)/stride) +
      uint32_t((end - first)%stride != 0);
  if (!g.rank()) {
    job.cross_ready = 0;
    job.count = 0;
    if (cuts > J::SLOTS) job.valid = 0;
  }
  g.sync();
  if (!job.valid) return;
  for (uint32_t h = g.rank(); h < merkle::PEAKS; h += g.size()) {
    const uint64_t width = uint64_t(1) << h;
#if TC_CB_DIRECT_ROLL_CUTS
    if (cuts && !(end & width)) for (auto& b : job.next.tree.peaks[h]) b = 0;
#endif
    const uint64_t edge = begin & ~(width - 1);
    // If the low half's end cannot be a future peak, no checkpoint needs it.
    if (edge == begin || (edge & width) || width > end - edge) continue;
#if TC_CB_DIRECT_ROLL_CUTS
    rolling_direct_cross(job, opening, begin, h);
#else
    auto& frontier = job.cross_state[h];
    frontier = opening.tree;
    if (!job.range.extend(begin, edge+width, frontier)) continue;
    merkle::copy32(job.cross_root[h], frontier.peaks[h]);
#endif
    atomicOr(reinterpret_cast<unsigned long long*>(&job.cross_ready), 1ull << h);
  }
  g.sync();
  for (uint32_t i = g.rank(); i < cuts; i += g.size()) {
    const uint64_t offset = uint64_t(i) * stride;
    const uint64_t cut = first + (offset < end - first ? offset : end - first);
    const uint64_t prev = i ? first + (offset - stride) : begin;
    uint64_t last = 0;
    for (uint32_t k = uint32_t(cut-begin); k > prev-begin; --k) {
      if (w->admissions[k-1] != auth::APPLIED) continue;
#if TC_WORM_VM
      last = rolling_event_end(w->results[k-1]);
#else
      last = w->results[k-1].position;
#endif
      break;
    }
    job.interval_applied[i] = last;
    auto& prefix = job.ready[i];
    prefix.ordered = cut;
    prefix.view = x.in.node.view;
    copy32(prefix.anchor, x.in.node.id);
    if (!rolling_index_cut(job, opening, begin, cut, i, cuts)) atomicAnd(&job.valid, 0u);
  }
  g.sync();
  for (uint32_t i = g.rank(); i < cuts; i += g.size()) {
    uint64_t last = opening.applied;
    for (uint32_t j = i+1; j; --j) {
      if (!job.interval_applied[j-1]) continue;
      last = job.interval_applied[j-1];
      break;
    }
    job.ready[i].applied = last;
    if (i+1 == cuts) job.next.applied = last;
  }
  g.sync();
  if (!g.rank()) {
    job.count = cuts;
    if (job.next.applied != x.out.result.executed) job.valid = 0;
    copy32(job.next.anchor, x.in.node.id);
  }
  g.sync();
}
#endif

// Build after canonical execution and the state check. The candidate and its
// rolling frontier use the same scratch ownership. The grid never publishes
// from this routine, so a speculative job can take the same path.
template<typename X, typename W, typename S, typename G>
__device__ __noinline__ void rolling_build(const X& x, const W* w, S* scratch, G g, bool levels_ready = false) {
  auto& job = scratch->rolling;
  const uint64_t end = x.in.node.position, begin = end - x.in.count;
  const auto& current = tc_rolling_frontier[x.identity];
  if (!g.rank()) {
    job.valid = current.tree.size == begin && current.applied == x.parent_executed
      && (!begin || equal(current.anchor, x.execution_parent, 32));
    job.count = 0;
#if TC_CB_DIRECT_ROLL_CUTS && TC_CB_CHAIN_CUT_WORKERS
    if (job.valid && (!parallel_rolling_cuts || begin == end)) job.next = current;
#else
    if (job.valid) job.next = current;
#endif
  }
  g.sync();
  if (!job.valid) return;

  if (!levels_ready) {
    const auth::Request* events = x.in.events;
    for (uint32_t i = g.rank(); i < x.in.count; i += g.size()) {
      const auto& event = events[i];
      uint8_t frame[32];
      Sha256 h; sha_init(&h); sha_update(&h, event.bytes, event.length); sha_final(&h, frame);
      const auto admission = w->admissions[i];
      const uint8_t* receipt = admission == auth::APPLIED
        ? scratch->leaves[w->results[i].position - x.parent_executed - 1] : nullptr;
      rolling_leaf(begin + i, admission, frame, receipt, job.range.leaves[i]);
  #if TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE)
      const auto& witness = tc_rolling_witness;
      if (witness.records && witness.validator == x.identity && end <= witness.capacity) {
        auto& record = witness.records[begin + i];
        record.backlog_index = rolling_backlog_index(event);
        record.admission = admission;
        for (uint32_t k = 0; k < 32; ++k) record.receipt[k] = receipt ? receipt[k] : 0;
      }
  #endif
    }
    g.sync();
    for (uint32_t level = 1; x.in.count >> level; ++level) {
      job.range.build_level(begin, end, level, g.rank(), g.size());
      g.sync();
    }
  }

#if TC_CB_CHAIN_CUT_WORKERS
  const uint64_t cut_start = !g.rank() ? cut_now() : 0;
  if (parallel_rolling_cuts) {
    rolling_make_independent(job, current, w, x, g, begin, end);
    if (!g.rank()) {
      ++rolling_cut_measure[0];
      rolling_cut_measure[1] += job.count;
      rolling_cut_measure[2] += cut_now() - cut_start;
    }
    return;
  }
#endif
  if (!g.rank()) {
    uint64_t at = begin;
    const uint64_t stride = selected_roll_stride;
    while (at < end) {
      const uint64_t to_stride = stride - (at & (stride - 1));
      const uint64_t cut = at + (to_stride < end - at ? to_stride : end - at);
      if (!job.range.extend(begin, cut, job.next.tree) || job.count == job.SLOTS) {
        job.valid = 0;
        break;
      }
      for (uint32_t i = uint32_t(cut - begin); i > at - begin; --i) {
        if (w->admissions[i - 1] != auth::APPLIED) continue;
#if TC_WORM_VM
        job.next.applied = rolling_event_end(w->results[i - 1]);
#else
        job.next.applied = w->results[i - 1].position;
#endif
        break;
      }
      auto& prefix = job.ready[job.count++];
      prefix.ordered = cut; prefix.applied = job.next.applied; prefix.view = x.in.node.view;
      copy32(prefix.anchor, x.in.node.id);
      merkle::transcript_tree(job.next.tree, prefix.root);
      at = cut;
    }
    if (job.next.applied != x.out.result.executed) job.valid = 0;
    copy32(job.next.anchor, x.in.node.id);
  }
#if TC_CB_CHAIN_CUT_WORKERS
  if (!g.rank()) {
    ++rolling_cut_measure[0];
    rolling_cut_measure[1] += job.count;
    rolling_cut_measure[2] += cut_now() - cut_start;
  }
#endif
  g.sync();
}

template<typename X, typename S> TC_FN void rolling_commit(const X& x, const S& scratch) {
  const uint32_t v = x.identity;
  auto& current = tc_rolling_frontier[v];
  const auto& job = scratch.rolling;
  if (!job.valid || current.tree.size != x.in.node.position - x.in.count
      || job.next.tree.size != x.in.node.position || job.next.applied != x.out.result.executed
      || !equal(job.next.anchor, x.in.node.id, 32)) {
    ++tc_rolling_unavailable[v];
    return;
  }
  current = job.next;
  tc_rolling_produced[v] += job.count;
  auto& ready = tc_rolling_ready[v];
  for (uint32_t i = 0; i < job.count; ++i) ready.prefixes[ready.next++ % ROLL_READY] = job.ready[i];
#if TC_CB_CHAIN_RECEIPT_VOTES && defined(TC_LOAD_SOURCE)
  auto& witness = tc_rolling_witness;
  if (witness.records && witness.validator == v && current.tree.size <= witness.capacity &&
      witness.published == x.in.node.position - x.in.count) witness.published = current.tree.size;
#endif
}

}  // namespace tc::consensus::coreb
