#pragma once
// Included in namespace consensus::batch. The message suggests immutable data
// for one direct successor. Its batch roots must already have authenticated
// availability promises here. It never enters a vote, history or result cache.
#if TC_CB_DATA_PREVIEW
constexpr uint32_t DATA_PREVIEW_RUNS = 16;
struct DataPreviewPart { uint8_t root[32]; uint32_t bytes; };
struct DataPreview {
  uint64_t view;
  uint32_t source, width, parts;
  uint8_t parent[32], root[32];
  DataPreviewPart part[DATA_PREVIEW_RUNS];
};
struct DataPreviewWork {
  DataPreview pending;  // only replaced after the entire incoming hint passed its checks
  DataPreview building;
  uint8_t hashes[DATA_PREVIEW_RUNS][32];
  uint64_t sent_view;
  unsigned long long counts[8];
};
__device__ DataPreviewWork tc_data_preview[WIRE_IDS];

// Each part covers the same power-of-two number of consecutive leaves.
// Odd last subtrees are promoted by the same rule as the ordinary ORDER job.
TC_FN void preview_root(const DataPreview& p, uint8_t (*hashes)[32], uint8_t* out) {
  for (uint32_t i = 0; i < p.parts; ++i) copy32(hashes[i], p.part[i].root);
  for (uint32_t n = p.parts; n > 1; n = (n + 1) >> 1) {
    for (uint32_t i = 0; i < n / 2; ++i) {
      uint8_t digest[32];
      proposal::hash_pair(hashes[2 * i], hashes[2 * i + 1], digest);
      copy32(hashes[i], digest);
    }
    if (n & 1u) copy32(hashes[n / 2], hashes[n - 1]);
  }
  copy32(out, hashes[0]);
}

template<typename A>
__device__ __noinline__ void preview_send(A& a, uint64_t view, const Node& parent,
                                          uint32_t count, const uint8_t* order_root) {
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || !count || count > MAX || parent.view == UINT64_MAX || view != parent.view + 1 ||
      a.replica.stable.safety.view != parent.view || a.replica.stable.safety.timeout_sent ||
      a.replica.stable.proposed.view != parent.view || !equal(a.replica.stable.proposed.node, parent.id, 32) ||
      transport::unsent_destinations(a.link, SLOT_DATA_PREVIEW)) return;
  auto& work = tc_data_preview[v];
  if (work.sent_view >= view) return;
  // A stale or partial plan simply uses the ordinary reference messages.
  auto& hint = work.building;
  hint.parts = 0; hint.width = 0;
  for (uint32_t i = 0; i < count;) {
    if (hint.parts == DATA_PREVIEW_RUNS) return;
    const uint64_t first = tc_wire_num[v][i];
    const Entry* match = nullptr;
    for (uint32_t k = 0; k < WIRE_SLOTS; ++k) {
      const auto& e = tc_wire[v][k];
      if (e.state == W_HELD && e.kind == BODY_CLIENT && e.admitted && e.number_base == first) { match = &e; break; }
    }
    if (!match) return;
    const auto& e = *match;
    if (!hint.parts) hint.width = e.admitted;
    if ((hint.width & (hint.width - 1)) || e.admitted != hint.width || e.admitted > count - i ||
        first > UINT64_MAX - (e.admitted - 1) || tc_wire_num[v][i + e.admitted - 1] != first + e.admitted - 1)
      return;
    auto& part = hint.part[hint.parts++];
    copy32(part.root, e.root); part.bytes = e.kept_bytes;
    i += e.admitted;
  }
  preview_root(hint, work.hashes, hint.root);
  if (!equal(hint.root, order_root, 32)) return;
  auto w = start_message(a, COMMAND_MESSAGE);
  w.u32(DATA_PREVIEW_KIND_); w.u64(view); w.bytes(parent.id, 32); w.u32(hint.width); w.u32(hint.parts);
  for (uint32_t i = 0; i < hint.parts; ++i) { w.bytes(hint.part[i].root, 32); w.u32(hint.part[i].bytes); }
  if (w.ok && transport::queue(a.link, SLOT_DATA_PREVIEW, w.data, w.used, validator_destinations(a))) {
    work.sent_view = view; ++work.counts[0];
  }
}

template<typename A>
__device__ __noinline__ bool preview_take(A& a, uint32_t source, const uint8_t* bytes, uint32_t length) {
  constexpr uint32_t fixed = 4 + 8 + 32 + 4 + 4, item = 32 + 4;
  const uint32_t v = a.link.identity;
  if (v >= WIRE_IDS || source >= A::N_ || source >= 32 || source == v || length < fixed ||
      auth::read32(bytes) != DATA_PREVIEW_KIND_) return false;
  auto& work = tc_data_preview[v];
  const uint64_t view = auth::read64(bytes + 4);
  const uint8_t* parent = bytes + 12;
  const uint32_t width = auth::read32(bytes + 44), parts = auth::read32(bytes + 48);
  if (!width || (width & (width - 1)) || !parts || parts > DATA_PREVIEW_RUNS ||
      width > MAX / parts || length != fixed + item * parts) return false;
  auto& r = a.replica; const auto& safety = r.stable.safety;
  if (r.recovering || r.stable.halted || r.stable.stopped || a.catchup.active || !view ||
      view < safety.view || view - safety.view > 1 || safety.timeout_sent) return false;
  const auto at = find(r.history, parent);
  if (at >= A::BRANCHES_ || r.history.entries[at].node.view != view - 1 ||
      !extends(r.history, parent, safety.committed)) return false;
  Term term{};
  if (!view_term(r.history, safety, parent, view, term) || term_leader<A::N_>(term.term) != source) return false;
  if (work.pending.parts && work.pending.view >= view) return true;
  auto& hint = work.building;
  hint.view = view; hint.source = source; hint.parts = parts; hint.width = width; copy32(hint.parent, parent);
  for (uint32_t i = 0; i < parts; ++i) {
    const uint8_t* b = bytes + fixed + i * item;
    const uint32_t size = auth::read32(b + 32);
    if (uint64_t(size) < uint64_t(width) * (4 + proposal::REQUEST_MIN) ||
        uint64_t(size) > uint64_t(width) * (4 + proposal::REQUEST_MAX)) return false;
    // The hint's claimed order is untrusted. Only fetch content that a
    // verified quorum, including the indicated source, already promised.
    const auto* tally = avail_find(v, b);
    if (!tally || tally->weight < a.committee.quorum || !(tally->mask & (1u << source))) {
      ++work.counts[2]; return false;
    }
    copy32(hint.part[i].root, b); hint.part[i].bytes = size;
  }
  preview_root(hint, work.hashes, hint.root);
  work.pending = hint; ++work.counts[1];
  for (uint32_t i = 0; i < parts; ++i) {
    const auto& part = hint.part[i];
    if (ref_entry(v, part.root, width, part.bytes) == WIRE_SLOTS) {
      // Best effort. Avoid displacing any canonical fetch from want_live;
      // an unserved hint falls back to the ordinary proposal's fetch.
      if (want_send(a, source, part.root)) ++work.counts[3];
    }
  }
  return true;
}

// Checked only when the ordinary header and all independently authenticated
// reference fragments have arrived and the COPY job has pinned their data.
// The UDP source of a hint cannot authorize a proposal or arrival notes.
template<typename A, typename Assembly>
TC_FN bool preview_matches(A& a, uint32_t source, const Assembly& s, const WireAsm& w, uint8_t* out) {
  const uint32_t v = a.link.identity;
  auto& work = tc_data_preview[v]; const auto& p = work.pending;
  if (!p.parts || p.view != s.cmd.node.view || p.source != source || !equal(p.parent, s.cmd.node.parent, 32)) return false;
  const auto& target = s.cmd.events;
  if (!target.live() || target.count < s.h.count || s.h.count != uint64_t(p.width) * p.parts ||
      w.runs != p.parts || !equal(s.cmd.node.history, p.root, 32)) {
    ++work.counts[4]; return false;
  }
  uint32_t used = 0;
  for (uint32_t i = 0; i < w.runs; ++i) {
    const auto& run = w.run[i];
    if (run.slot >= WIRE_SLOTS || run.first % p.width || run.from || run.count != p.width) return false;
    const uint32_t k = run.first / p.width;
    if (k >= p.parts || (used & (1u << k))) return false;
    const auto& e = tc_wire[v][run.slot];
    if (run.entry != &e || run.dst != target.at + run.first || run.span.at != target.at ||
        run.span.ring != target.ring || run.span.start != target.start || run.span.count != target.count ||
        !e.pins || e.generation != run.generation || e.state != W_HELD || e.admitted != p.width ||
        e.kept_bytes != p.part[k].bytes || !equal(p.part[k].root, e.root, 32)) return false;
    used |= 1u << k;
  }
  copy32(out, p.root); ++work.counts[5]; work.counts[6] += s.h.count;
  return true;
}

extern "C" __global__ void tc_coreb_data_preview_read(uint32_t v, uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x && v < WIRE_IDS)
    for (unsigned i = 0; i < 8; ++i) out[i] = tc_data_preview[v].counts[i];
}
#endif
