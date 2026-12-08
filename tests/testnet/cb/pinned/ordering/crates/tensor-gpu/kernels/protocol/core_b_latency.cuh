#pragma once

// Optional runner samples for whole client batches emitted by reference.
// Every timestamp is from the publishing validator's GPU clock.
constexpr uint32_t LAT_BATCHES = 32768, LAT_NODES = 32;
constexpr uint32_t LAT_AGREEMENT = 8192, LAT_AGREEMENT_WORDS = 5;
enum LatencyStage : uint32_t { LAT_ARRIVED, LAT_ADMITTED, LAT_PUBLISHED, LAT_DECIDED, LAT_EXECUTED, LAT_CERTIFIED, LAT_WORDS };

struct LatencyNode {
  uint64_t position;
  uint8_t id[32];
  uint32_t first, count;
};
struct BatchLatency {
  uint64_t sample[LAT_BATCHES][LAT_WORDS];
  LatencyNode nodes[LAT_NODES];
  uint64_t offered, recorded_orders, dropped;
  uint32_t next_node, count;
};
__device__ BatchLatency tc_batch_latency[batch::WIRE_IDS];

struct ProposalLatency {
  uint64_t view, position, orders, published, quorum;
};
struct AgreementLatency {
  ProposalLatency samples[LAT_AGREEMENT];
  uint8_t last_id[32];
  uint32_t count, dropped;
};
__device__ AgreementLatency tc_agreement_latency[batch::WIRE_IDS];

__device__ __noinline__ void latency_proposal(uint32_t v, const Node& node, uint32_t orders) {
  if (v >= batch::WIRE_IDS) return;
  auto& l = tc_agreement_latency[v];
  if (l.count && node.view <= l.samples[l.count - 1].view) return;
  if (l.count == LAT_AGREEMENT) { ++l.dropped; return; }
  l.samples[l.count++] = {node.view, node.position, orders, now_ns(), 0};
  copy32(l.last_id, node.id);
}

__device__ __noinline__ void latency_quorum(uint32_t v, const Statement& statement) {
  if (v >= batch::WIRE_IDS) return;
  auto& l = tc_agreement_latency[v];
  if (!l.count || !equal(l.last_id, statement.node, 32)) return;
  auto& s = l.samples[l.count - 1];
  if (!s.quorum && s.view == statement.view) s.quorum = now_ns();
}

TC_FN LatencyNode* latency_find(BatchLatency& l, uint64_t position, const uint8_t* id) {
  for (uint32_t i = 0; i < LAT_NODES; ++i) {
    auto& n = l.nodes[i];
    if (n.count && n.position == position && equal(n.id, id, 32)) return &n;
  }
  return nullptr;
}

__device__ __noinline__ void latency_published(uint32_t v, const Node& node, uint32_t parts) {
  if (v >= batch::WIRE_IDS) return;
  auto& l = tc_batch_latency[v];
  if (latency_find(l, node.position, node.id)) return;
  const auto& w = batch::tc_wire_lane[v];
  const uint32_t first = l.count;
  const uint64_t now = now_ns();
  for (uint32_t p = 0; p < parts; ++p) {
    if (!w.part_ref[p]) continue;
    const uint32_t slot = w.ref_slot[w.part_ref[p] - 1];
    const auto& e = batch::tc_wire[v][slot];
    if (e.kind != batch::BODY_CLIENT || !e.pad2) continue;
    ++l.offered;
    if (l.count == LAT_BATCHES) { ++l.dropped; continue; }
    auto& s = l.sample[l.count++];
    s[LAT_ARRIVED] = e.pad2;
    s[LAT_ADMITTED] = batch::tc_wire_admitted_ns[v][slot];
    s[LAT_PUBLISHED] = now;
    s[LAT_DECIDED] = s[LAT_EXECUTED] = s[LAT_CERTIFIED] = 0;
    l.recorded_orders += e.admitted;
  }
  if (l.count == first) return;
  auto& n = l.nodes[l.next_node++ % LAT_NODES];
  n.position = node.position; copy32(n.id, node.id); n.first = first; n.count = l.count - first;
}

__device__ __noinline__ void latency_mark(uint32_t v, uint64_t position, const uint8_t* id, LatencyStage stage, uint64_t now) {
  auto& l = tc_batch_latency[v];
  if (!l.count) return;
  const LatencyNode* n = latency_find(l, position, id);
  if (!n) return;
  for (uint32_t i = n->first; i < n->first + n->count; ++i)
    if (!l.sample[i][stage]) l.sample[i][stage] = now;
}
