#include "core_b_tx_hold_stats.cuh"  // outbound ring holds
// Included inside the funded fixture after its GPU state definition. The
// manifest supplies expected roots and sizes, while every request enters
// the leader's zeroed source arena through the external socket.
namespace api_source {
#if TC_CB_EDGE_SIGNATURE
#include "core_b_external_api_edge_queue.cuh"
#endif
namespace api = tc::consensus::coreb::external_api;
// A range's first stream position (range ring: also for a range whose slot was reused, from the repair ring).
#if TC_CB_TERM_RANGE_RING
TC_FN uint64_t range_begin(uint32_t k);
TC_FN uint32_t range_count(uint32_t k);
#else
#define range_begin(k) live.ranges[k].begin
#define range_count(k) state.counts[k]
#endif
static_assert(api::RECORDS==batch::MAX);
__device__ uint8_t* ingress;
__device__ api::Outbox* outbox;
__device__ uint64_t accepted, duplicate, rejected, sent;
// Datagrams from an address that is not an API client's (closed: not peer slot 5): counted and dropped. Not
// `rejected`, which the driver fails a term on: a stray datagram must not cost a clean term end.
// malformed: a client's datagram that does not decode as a transport fragment or whose request framing the leader
// refuses (assemble: tag, lengths, batch counts and kinds, a client-chosen slot it cannot file). Both are outside
// input, counted and dropped; neither fails a term. `rejected` is kept (stats word 2) but nothing outside input
// reaches it: every path that used to bump it is one of these.
__device__ uint64_t strays, malformed;
__device__ RangeArray<uint32_t> arrived;
__device__ uint32_t next_response;
__device__ uint32_t early_fanout;
__device__ RangeArray<uint32_t> fixed_layout, prefix;
#if TC_CB_TERM_API_GRID_RX
__device__ uint32_t grid_rx_enabled;
__device__ RangeArray<uint32_t> received_count, received_prefix;
#if TC_CB_INGRESS_AUTH
namespace ia = tc::consensus::coreb::ingress_auth;
__device__ const ia::Registry* ingress_keys;
__device__ ia::Fact* ingress_facts;
__device__ uint32_t ingress_auth_enabled;
__device__ RangeArray<unsigned long long> ingress_auth_start, ingress_auth_closed;
__device__ RangeArray<unsigned long long> ingress_auth_last, ingress_auth_checked;
__device__ unsigned long long ingress_auth_negative, ingress_auth_missing, ingress_auth_conflict;
extern "C" __global__ void tc_term_ingress_auth_config(const ia::Registry* keys, ia::Fact* facts,
                                                       uint32_t mode, uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  if (keys && facts && mode <= 3 && !live.who && !live.published && !accepted) {
    ingress_keys = keys;
    ingress_facts = facts;
    ingress_auth_enabled = mode;
  }
  out[0] = sizeof(ia::Registry); out[1] = sizeof(ia::Fact);
  out[2] = ia::CAP; out[3] = ingress_auth_enabled;
}
extern "C" __global__ void tc_term_ingress_auth_stats(uint64_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  uint64_t checked = 0, early = 0, early_ranges = 0;
  for (uint32_t k = range_ring::held_from(); k < open_count(); ++k) {  // ring: the ranges held here
    checked += ingress_auth_checked[k];
    if (ingress_auth_checked[k] && ingress_auth_last[k] < ingress_auth_closed[k]) {
      early += ingress_auth_checked[k];
      ++early_ranges;
    }
  }
  out[0] = checked; out[1] = early; out[2] = early_ranges;
  out[3] = ingress_auth_negative; out[4] = ingress_auth_missing; out[5] = ingress_auth_conflict;
}
#endif
__device__ uint64_t gap_retry_ns, gap_last_ns, gap_probes, gap_requested_orders;
__device__ uint64_t gap_witness, gap_witness_turns;
using GapWitness = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
TC_FN void publish_gap_witness(uint32_t range, uint32_t end) {
  GapWitness(gap_witness).fetch_max((uint64_t(range) << 32) | end, cuda::memory_order_release);
}
#endif
__device__ RangeArray<uint32_t[(api::RECORDS+31)/32]> present;
__device__ uint64_t received_packets, enqueued_packets;
__device__ uint32_t timing, warp_responses, body_lookahead;
__device__ TxEndpoint reply_endpoint;
__device__ uint32_t reply_credit, reply_error;
__device__ uint64_t reply_turns, reply_work_turns;

using ReplyCredit = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

TC_FN void release_reply_credit(uint32_t checked) {
  if (reply_endpoint.wire.out_capacity) ReplyCredit(reply_credit).store(checked, cuda::memory_order_release);
}

extern "C" __global__ void tc_term_funded_api_detach_reply(const tc_wire_attach* wire, uint32_t* ready) {
  if (blockIdx.x || threadIdx.x) return;
  *ready = 0;
  if (live.who || live.published || !ingress || !outbox || !warp_responses || reply_endpoint.wire.out_capacity ||
      wire->version != TC_WIRE_ABI_VERSION || !wire->out_capacity ||
      (wire->out_capacity & (wire->out_capacity - 1)) || !wire->out_records || !wire->out_head ||
      !wire->out_tail || wire->out_head == endpoints[0].wire.out_head) return;
  reply_endpoint.wire = *wire;
  *ready = 1;
}
__device__ RangeArray<uint64_t> ingress_ready_at, first_response_at, last_response_at;
constexpr uint32_t TRADE_BYTES=auth::HEADER_BYTES+64+2+64, STRIDE=4+TRADE_BYTES;
constexpr uint32_t BATCH_HEADER=28;
constexpr uint32_t COMPACT_HEADER = BATCH_HEADER + 32;
TC_CONST uint8_t COMPACT_TAG[16] = "TC/api-pack/v1";
TC_FN bool assemble_compact(const transport::Fragment& frame);
constexpr uint32_t BATCH_MAX=(transport::FRAGMENT_BYTES-BATCH_HEADER)/TRADE_BYTES;
constexpr uint32_t FRAMES_PER_RANGE=(api::RECORDS+api::PER_PACKET-1)/api::PER_PACKET;
constexpr uint32_t COMPACT_REPLY_BYTES=68, BODY_REPLY_BYTES=28, BODY_REPLY_HEADER=api::HEADER+32;
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
constexpr uint32_t COMPACT_REPLY_ROWS=(transport::FRAGMENT_BYTES-api::HEADER)/COMPACT_REPLY_BYTES;
// Format 3, identity prefixed: the body-bound row
// (28 bytes: admission, kind, status, reason and the outcome) behind the first 8 bytes of the request's
// SHA-256 identity, and the range's first stream position once in the header. A client that does not
// know the order finds each row's request by that prefix (its own requests, sorted) and derives the
// row's position from the header; it is the format arrival runs use, at the rows per datagram of
// format 2 (32) instead of format 1's 17.
constexpr uint32_t PREFIX_REPLY_BYTES=36, PREFIX_REPLY_HEADER=api::HEADER+8;
constexpr uint32_t PREFIX_REPLY_ROWS=(transport::FRAGMENT_BYTES-PREFIX_REPLY_HEADER)/PREFIX_REPLY_BYTES;
static_assert(COMPACT_REPLY_ROWS>api::PER_PACKET &&
              BODY_REPLY_HEADER+api::BODY_REPLY_ROWS*BODY_REPLY_BYTES<=transport::FRAGMENT_BYTES &&
              PREFIX_REPLY_ROWS==api::BODY_REPLY_ROWS);
__device__ uint32_t reply_format;
TC_FN uint32_t result_packet_rows() {
  return reply_format==3 ? PREFIX_REPLY_ROWS : reply_format==2 ? api::BODY_REPLY_ROWS :
         reply_format==1 ? COMPACT_REPLY_ROWS : api::PER_PACKET;
}
TC_FN uint32_t result_record_bytes() {
  return reply_format==3 ? PREFIX_REPLY_BYTES : reply_format==2 ? BODY_REPLY_BYTES :
         reply_format==1 ? COMPACT_REPLY_BYTES : sizeof(api::Result);
}
// Every reply datagram states, right after its header, how many
// requests of this term before its first row the engine refused (u32 `shift`). A refused request
// takes no execution position, so an applied row's position is its slot + 1 - shift - (refused rows
// before it in the datagram). Rows follow the shift; rows per datagram are unchanged.
TC_FN uint32_t result_shift_offset() {
  return reply_format==3 ? PREFIX_REPLY_HEADER : reply_format==2 ? BODY_REPLY_HEADER : api::HEADER;
}
#else
constexpr uint32_t COMPACT_REPLY_ROWS=(transport::FRAGMENT_BYTES-api::HEADER)/COMPACT_REPLY_BYTES;
static_assert(COMPACT_REPLY_ROWS>api::PER_PACKET &&
              BODY_REPLY_HEADER+api::BODY_REPLY_ROWS*BODY_REPLY_BYTES<=transport::FRAGMENT_BYTES);
__device__ uint32_t reply_format;
TC_FN uint32_t result_packet_rows() {
  return reply_format==2 ? api::BODY_REPLY_ROWS : reply_format==1 ? COMPACT_REPLY_ROWS : api::PER_PACKET;
}
TC_FN uint32_t result_record_bytes() {
  return reply_format==2 ? BODY_REPLY_BYTES : reply_format==1 ? COMPACT_REPLY_BYTES : sizeof(api::Result);
}
TC_FN uint32_t result_shift_offset() { return reply_format==2 ? BODY_REPLY_HEADER : api::HEADER; }
#endif
constexpr uint32_t SHIFT_BYTES=4;
TC_FN uint32_t result_packet_header() { return result_shift_offset()+SHIFT_BYTES; }
static_assert(api::HEADER+SHIFT_BYTES+api::PER_PACKET*sizeof(api::Result)<=transport::FRAGMENT_BYTES &&
              api::HEADER+SHIFT_BYTES+COMPACT_REPLY_ROWS*COMPACT_REPLY_BYTES<=transport::FRAGMENT_BYTES &&
              BODY_REPLY_HEADER+SHIFT_BYTES+api::BODY_REPLY_ROWS*BODY_REPLY_BYTES<=transport::FRAGMENT_BYTES);
#if TC_CB_TERM_ARRIVAL
static_assert(PREFIX_REPLY_HEADER+SHIFT_BYTES+PREFIX_REPLY_ROWS*PREFIX_REPLY_BYTES<=transport::FRAGMENT_BYTES);
#endif
// Refusals before the next row to send (replies leave in range and row order, on either reply path).
__device__ uint32_t reply_refused;
TC_FN uint32_t refused_row(const api::Result& row) { return row.admission!=auth::APPLIED; }

extern "C" __global__ void tc_term_funded_api_compact_results(uint32_t format) {
  if (blockIdx.x || threadIdx.x) return;
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
  if (live.who || !ingress || !outbox || accepted || live.published || format<1 || format>3) {
#else
  if (live.who || !ingress || !outbox || accepted || live.published || format<1 || format>2) {
#endif
    live.error=95;
    return;
  }
  reply_format=format;
  outbox->compact_body_replies=format==2;
}

TC_FN bool result_fits(const api::Result& row) {
  return row.kind<=255 && row.admission<=255 && !row.reserved[0] && !row.reserved[1] && !row.pad;
}

// `refused`: the requests of this term before this row that the engine refused.
TC_FN bool wire_result_fits(const api::Result& row,uint32_t k,uint32_t position,uint32_t refused) {
  if (!result_fits(row)) return false;
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
  if (reply_format<2) return true;  // formats 2 and 3 carry no position: the client derives it
#else
  if (reply_format!=2) return true;
#endif
  const uint64_t expected=row.admission==auth::APPLIED ? range_begin(k)+position+1-refused : 0;
  return row.position==expected;
}

TC_FN uint32_t result_word(const api::Result& row,uint32_t word) {
  const auto* raw=reinterpret_cast<const uint8_t*>(&row);
  if (word<10) return auth::read32(raw+4*word);
#if TC_REFUSAL_MUTANT==1  // broken build (fix-refusal selftest): every row goes out as applied
  if (word==10) return (row.kind<<8) | (uint32_t(row.status)<<16) | (uint32_t(row.reason)<<24);
#endif
  if (word==10) return row.admission | (row.kind<<8) | (uint32_t(row.status)<<16) | (uint32_t(row.reason)<<24);
  if (word==11) return row.control;
  if (word<15) return auth::read32(raw+56+4*(word-12));
  return auth::read32(raw+72+4*(word-15));
}
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
// Word `word` of a row as the configured format puts it on the wire.
TC_FN uint32_t wire_word(const api::Result& row,uint32_t word) {
  if (reply_format==2) return result_word(row,10+word);
  if (reply_format==3) return result_word(row,word<2 ? word : word+8);  // identity prefix, then format 2's row
  return result_word(row,word);
}
#endif

__device__ uint32_t response_frame_budget=FRAMES_PER_RANGE;
__device__ uint32_t rx_multiplier;
__device__ uint64_t rx_nonempty, rx_capped, rx_peak_visible, rx_service_ns;
__device__ uint64_t rx_peak_service_ns, rx_peak_backlog_gap_ns, rx_backlog_at;

constexpr uint32_t REPAIR_QUEUE=4096, REPAIR_BUDGET=16;
// Retain results until client completion, within the fixture's loaded
// manifest. The source copies only committed data from the normal outbox.
__device__ api::Result* repair_records;
__device__ uint32_t repair_offset[MAX_RANGES], repair_group_offset[MAX_RANGES], repair_floor;
// Reply repair has its own runtime depth. Its owner, frame history and
// range metadata may outlive the ordering slot (including in a compact build).
constexpr uint32_t REPAIR_CAP = CORPUS_RANGES;
static_assert(REPAIR_CAP >= MAX_RANGES);
__device__ uint32_t repair_slots, repair_slot_owner[REPAIR_CAP];
__device__ uint8_t* repair_group_roots;
__device__ bool repair_complete;
#if TC_CB_TERM_RANGE_RING
__device__ uint32_t repair_head, repair_tail;
__device__ uint64_t repair_queue[REPAIR_QUEUE];  // k * FRAMES_PER_RANGE + frame: k is unbounded in a ring term
#else
__device__ uint32_t repair_head, repair_tail, repair_queue[REPAIR_QUEUE];
#endif
// One outstanding copy per committed frame. A sent datagram can still be lost.
__device__ uint8_t repair_pending[REPAIR_CAP][FRAMES_PER_RANGE];
__device__ uint32_t repair_shift[REPAIR_CAP][FRAMES_PER_RANGE];  // each datagram's shift, as first sent
__device__ uint64_t repair_accepted, repair_rejected, repair_replayed;
// Open clients: repair asks merged into what was queued (nothing new to send), and terminal tokens refused (an
// open leader takes the term's end of repairs only from the operator: tc_term_funded_api_repair_finish).
__device__ uint64_t repair_merged, repair_tokens_refused;

TC_FN bool repair_slot_valid(uint32_t k) {
  return !repair_slots || repair_slot_owner[k % repair_slots] == k;
}
#if TC_CB_TERM_RANGE_RING
// Ring mode: reply repair outlives the range's slot. Everything repair needs
// lives in the repair ring, by repair slot (k % repair_slots): the records, the pending and shift rows, and
// copies of the range's request count and first position, taken when its first reply leaves.
__device__ uint32_t repair_max_records, repair_max_groups;
__device__ uint32_t repair_counts[REPAIR_CAP];
__device__ uint64_t repair_begins[REPAIR_CAP];
TC_FN uint32_t repair_row(uint32_t k) { return RANGE_RING_ON ? k % repair_slots : k; }
TC_FN uint32_t repair_records_at(uint32_t k) { return RANGE_RING_ON ? (k % repair_slots) * repair_max_records : repair_offset[k]; }
TC_FN uint32_t repair_groups_at(uint32_t k) { return RANGE_RING_ON ? (k % repair_slots) * repair_max_groups : repair_group_offset[k]; }
TC_FN uint32_t repair_count(uint32_t k) { return RANGE_RING_ON ? repair_counts[k % repair_slots] : state.counts[k]; }
TC_FN uint64_t range_begin(uint32_t k) {
  return RANGE_RING_ON && repair_slots && !range_ring::held(k) ? repair_begins[k % repair_slots] : live.ranges[k].begin;
}
// A range's width (the reply header's), likewise.
TC_FN uint32_t range_count(uint32_t k) {
  return RANGE_RING_ON && repair_slots && !range_ring::held(k) ? repair_counts[k % repair_slots] : state.counts[k];
}
// Range k's first reply leaves: its repair slot becomes k's (a slot taken from an older range starts clean).
TC_FN void repair_own(uint32_t k) {
  if (!repair_slots) return;
  const uint32_t s = k % repair_slots;
  if (RANGE_RING_ON && repair_slot_owner[s] != k) {
    for (uint32_t f = 0; f < FRAMES_PER_RANGE; ++f) { repair_pending[s][f] = 0; repair_shift[s][f] = 0; }
    repair_counts[s] = state.counts[k];
    repair_begins[s] = live.ranges[k].begin;
  }
  repair_slot_owner[s] = k;
}
#else
#define repair_row(k) (k)
#define repair_records_at(k) repair_offset[k]
#define repair_groups_at(k) repair_group_offset[k]
#define repair_count(k) state.counts[k]
#define repair_own(k) do { if (repair_slots) repair_slot_owner[(k) % repair_slots] = (k); } while (0)
#endif
// After the repair ring helpers: open clients' repair queue indexes through them.
#include "core_b_external_api_clients.cuh"  // TC_OPEN_CLIENTS

TC_FN uint64_t repair_size() {
  uint64_t records=0, groups=0;
  for (uint32_t k=0; k<range_ring::configured(state.count); ++k) {
    records+=state.counts[k];
    groups+=(state.counts[k]+api::BODY_REPLY_ROWS-1)/api::BODY_REPLY_ROWS;
  }
  return records*sizeof(api::Result)+32*groups;
}

TC_FN uint64_t repair_ring_size(uint32_t slots, uint32_t& max_records, uint32_t& max_groups) {
  max_records = 0;
  for (uint32_t k = 0; k < range_ring::configured(state.count); ++k)
    if (state.counts[k] > max_records) max_records = state.counts[k];
  max_groups = (max_records + api::BODY_REPLY_ROWS - 1) / api::BODY_REPLY_ROWS;
  return uint64_t(slots) * (uint64_t(max_records) * sizeof(api::Result) + 32ull * max_groups);
}

extern "C" __global__ void tc_term_funded_api_repair_size(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out=repair_size();
}

extern "C" __global__ void tc_term_funded_api_repair_ring_size(uint32_t slots, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  uint32_t mr = 0, mg = 0;
  *out = (slots >= 32 && slots <= REPAIR_CAP && state.configured) ? repair_ring_size(slots, mr, mg) : 0ull;
}

extern "C" __global__ void tc_term_funded_api_repair_attach(uint8_t* records, uint64_t bytes) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !ingress || !outbox || !records || !bytes ||
      repair_records || accepted || live.published || bytes!=repair_size()) { live.error=79; return; }
  if (RANGE_RING_ON) { live.error=79; return; }  // ring mode needs the repair ring (below)
  uint32_t begin=0, groups=0;
  for (uint32_t k=0; k<state.count; ++k) {
    repair_offset[k]=begin;
    repair_group_offset[k]=groups;
    begin+=state.counts[k];
    groups+=(state.counts[k]+api::BODY_REPLY_ROWS-1)/api::BODY_REPLY_ROWS;
  }
  repair_slots=0;
  repair_records=reinterpret_cast<api::Result*>(records);
  repair_group_roots=records+uint64_t(begin)*sizeof(api::Result);
}

extern "C" __global__ void tc_term_funded_api_repair_ring_attach(uint8_t* records, uint64_t bytes,
                                                                 uint32_t slots, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (out) out[0]=0;
  uint32_t mr=0, mg=0;
  const uint64_t need = (slots >= 32 && slots <= REPAIR_CAP && state.configured) ? repair_ring_size(slots, mr, mg) : 0ull;
  if (live.who || !ingress || !outbox || !records || !need ||
      repair_records || accepted || live.published || bytes!=need) { live.error=79; return; }
  for (uint32_t k=0; k<range_ring::configured(state.count); ++k) {
    const uint32_t s = k % slots;
    repair_offset[k] = s * mr;
    repair_group_offset[k] = s * mg;
  }
#if TC_CB_TERM_RANGE_RING
  repair_max_records = mr; repair_max_groups = mg;
#endif
  for (uint32_t s=0; s<slots; ++s) repair_slot_owner[s]=UINT32_MAX;
  repair_slots = slots;
  repair_records = reinterpret_cast<api::Result*>(records);
  repair_group_roots = records + uint64_t(slots) * uint64_t(mr) * sizeof(api::Result);
  if (out) out[0]=1;
}

extern "C" __global__ void tc_term_funded_api_repair_status(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=repair_complete;
  out[1]=repair_accepted;
  out[2]=repair_rejected;
  out[3]=repair_replayed;
}

// [0] repair asks merged into queued ones (open clients), [1] terminal tokens refused (open clients), [2] the
// repair queue's depth now.
extern "C" __global__ void tc_term_funded_api_repair_guard(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=repair_merged;
  out[1]=repair_tokens_refused;
  out[2]=repair_head-repair_tail;
}

// The operator's end of repairs: the gateway, the
// host's operator, says the term has really ended (run directory `terminal`), and the driver calls this until it
// takes. As the terminal token required: the ranges in use are cut at the term's end and every reply was released.
// The only way an open leader's repairs end; a closed leader takes the token from its registered client as well.
extern "C" __global__ void tc_term_funded_api_repair_finish(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if (live.who || !repair_records || !outbox) return;
#if TC_CB_TERM_ARRIVAL
  if (arrival::close_mode && !arrival::end_position) return;
  const uint32_t k=arrival::close_mode ? atomicAdd(&live.count,0u) : state.count;
#else
  const uint32_t k=state.count;
#endif
  const uint32_t released=min(atomicAdd(&outbox->released,0u),live.verified_commit);
  if (!k || released!=k) return;
  repair_floor=k;
  __threadfence();
  repair_complete=true;
  out[0]=1;
}

extern "C" __global__ void tc_term_funded_api_mode(uint8_t* arena) {
  if (blockIdx.x || threadIdx.x) return;
  const auto& peer=endpoints[0].wire.peers[api::ID-1];
  if (live.who || !state.configured || state.source!=arena || !arena || ingress ||
      (!TC_OPEN_CLIENTS && (!(peer.flags&TC_WIRE_PEER_PRESENT) || !peer.src_port[1] || !peer.port[1]))) {
    live.error=70;
    return;
  }
  ingress=arena;
  const uint32_t init_limit = state.source_slots ? min(state.count, state.source_slots) : state.count;
  for (uint32_t k=0; k<min(init_limit, range_ring::configured(state.count)); ++k) {
    auto* body=ingress+state.offsets[k];
    auth::write32(body,batch::BODY_KEPT);
    auth::write32(body+4,state.counts[k]);
  }
}

extern "C" __global__ void tc_term_funded_api_early_fanout() {
  if (!ingress || accepted || live.published) return;
  // The signed TRADE envelope has a fixed length. This writes only address
  // metadata, so ranges with variable length records use ordinary bulk TX.
  const uint32_t init_limit = state.source_slots ? min(state.count, state.source_slots) : state.count;
  for (uint32_t k=blockIdx.x; k<range_ring::configured(state.count); k+=gridDim.x) {  // ring: later ranges at reuse
    const uint32_t n=state.counts[k], header=batch::BODY_HEAD+8*n;
    if (state.sizes[k]!=header+n*STRIDE) continue;
    if (!threadIdx.x) fixed_layout[k]=1;
    if (k >= init_limit) continue;
    auto* offsets=ingress+state.offsets[k]+batch::BODY_HEAD;
    for (uint32_t i=threadIdx.x; i<n; i+=blockDim.x) {
      auth::write32(offsets+4*i,header+i*STRIDE);
      auth::write32(offsets+4*(n+i),i);
    }
  }
  if (!blockIdx.x && !threadIdx.x) early_fanout=1;
}

extern "C" __global__ void tc_term_funded_api_outbox_attach(api::Outbox* target) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !target || outbox || live.published) { live.error=71; return; }
  outbox=target;
}

extern "C" __global__ void tc_term_funded_api_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=accepted; out[1]=duplicate; out[2]=rejected; out[3]=sent;
}

extern "C" __global__ void tc_term_funded_api_strays(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out=strays;
}

extern "C" __global__ void tc_term_funded_api_malformed(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) *out=malformed;
}

extern "C" __global__ void tc_term_funded_api_packets(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=received_packets; out[1]=enqueued_packets;
}

extern "C" __global__ void tc_term_funded_api_timing() {
  if (!blockIdx.x && !threadIdx.x && ingress && !accepted) timing=1;
}

#if TC_CB_TERM_API_GRID_RX
extern "C" __global__ void tc_term_funded_api_gap_config(uint64_t retry) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !grid_rx_enabled || !warp_responses || !early_fanout || retry < 1000000 || accepted || live.published ||
      TC_OPEN_CLIENTS) {  // a gap probe asks the one registered client
    live.error=85;
    return;
  }
  gap_retry_ns=retry;
}

extern "C" __global__ void tc_term_funded_api_gap_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=gap_probes;
  out[1]=gap_requested_orders;
  out[2]=gap_witness_turns;
}
#endif
extern "C" __global__ void tc_term_funded_api_warp_responses() {
  if (!blockIdx.x && !threadIdx.x && ingress && !accepted) warp_responses=1;
}
extern "C" __global__ void tc_term_funded_api_response_budget(uint32_t ranges) {
  if (blockIdx.x || threadIdx.x) return;
  if (!ingress || !outbox || accepted || live.published || (ranges!=1 && ranges!=2 && ranges!=4)) {
    live.error=75;
    return;
  }
  response_frame_budget=FRAMES_PER_RANGE*ranges;
}
extern "C" __global__ void tc_term_funded_api_response_frame_budget(uint32_t frames) {
  if (blockIdx.x || threadIdx.x) return;
  if (!ingress || !outbox || accepted || live.published || !frames || frames>4*FRAMES_PER_RANGE) {
    live.error=75;
    return;
  }
  response_frame_budget=frames;
}
extern "C" __global__ void tc_term_funded_api_rx_budget(uint32_t multiplier) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !ingress || !outbox || accepted || live.published ||
      (multiplier!=1 && multiplier!=2 && multiplier!=4)) { live.error=76; return; }
  rx_multiplier=multiplier;
}
extern "C" __global__ void tc_term_funded_api_rx_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=rx_nonempty; out[1]=rx_capped; out[2]=rx_peak_visible; out[3]=rx_service_ns;
}

TC_FN uint64_t measure_rx_start(uint64_t visible, uint64_t budget) {
  const uint64_t start=now_ns();
  ++rx_nonempty;
  if (visible>budget) ++rx_capped;
  rx_peak_visible=max(rx_peak_visible,visible);
  if (rx_backlog_at) rx_peak_backlog_gap_ns=max(rx_peak_backlog_gap_ns,start-rx_backlog_at);
  return start;
}
TC_FN void measure_rx_finish(uint64_t start, bool backlog) {
  const uint64_t finish=now_ns(), duration=finish-start;
  rx_service_ns+=duration;
  rx_peak_service_ns=max(rx_peak_service_ns,duration);
  rx_backlog_at=backlog ? finish : 0;
}

extern "C" __global__ void tc_term_funded_api_body_lookahead(uint32_t extra) {
  if (blockIdx.x || threadIdx.x || !ingress || accepted || !early_fanout) return;
  if (extra > batch::WIRE_SLOTS_ - flight_limit) { live.error=74; return; }
  body_lookahead=extra;
}

extern "C" __global__ void tc_term_funded_api_stamps(uint64_t* out) {
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x, k=range_ring::export_base(state.count)+i;
  if (i>=range_ring::export_rows(state.count)) return;  // ring: the last ranges; one no longer held reads zero
  const bool held=range_ring::held(k);
  out[3*i]=held?ingress_ready_at[k]:0;
  out[3*i+1]=held?first_response_at[k]:0;
  out[3*i+2]=held?last_response_at[k]:0;
}

TC_FN bool ready(uint32_t k) {
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(k) && !atomicAdd(&arrival::made[k], 0u)) return false;
  __threadfence();
#endif
#if TC_CB_TERM_API_GRID_RX
  if (ingress && grid_rx_enabled) {
    if (!outbox || atomicAdd(&received_count[k],0u)!=state.counts[k]) return false;
    __threadfence();
    return true;
  }
#endif
  return !ingress || (outbox && arrived[k]==state.counts[k]);
}

TC_FN uint32_t sendable_at(uint32_t k, uint32_t published) {
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED
  if (arrival::mixed(k)) {
    if (!atomicAdd(&arrival::made[k], 0u)) return 0;
    __threadfence();
    return transport::count(state.sizes[k]);
  }
#endif
  if (k<published) return transport::count(state.sizes[k]);
  if (!fixed_layout[k]) {
#if TC_CB_TERM_ARRIVAL
    if (arrival::enabled) return 0;
#endif
    return ready(k) ? transport::count(state.sizes[k]) : 0;
  }
#if TC_CB_TERM_ARRIVAL
  // Stage B: with nothing in flight the open range is about to close short, at a layout that is not
  // known yet; its fragments leave after the close. (Under load it fills and leaves early as before.)
  if (arrival::close_mode) {
    const uint32_t open=atomicAdd(&arrival::cursor.k,0u);
    if (k==open && atomicAdd(&live.verified_commit,0u)==atomicAdd(&live.published,0u)) return 0;
    // Closed but its layout not published yet (the root and the short table come in the same lease).
    if (k<open && !atomicAdd(&arrival::made[k],0u)) return 0;
  }
#endif
  uint32_t count;
#if TC_CB_TERM_API_GRID_RX
  if (grid_rx_enabled) {
    count=atomicAdd(&received_prefix[k],0u);
    __threadfence();
  } else
#endif
  count=prefix[k];
  if (!count) return 0;
  if (count==state.counts[k]) return transport::count(state.sizes[k]);
  const uint32_t received=batch::BODY_HEAD+8*state.counts[k]+count*STRIDE;
  return received/transport::FRAGMENT_BYTES;
}

TC_FN uint32_t sendable(uint32_t k) { return sendable_at(k,live.published); }

#if TC_CB_TERM_API_GRID_RX
TC_FN void publish_arrivals(uint32_t k) {
#if TC_CB_INGRESS_AUTH
  if (ingress_auth_enabled && arrival::enabled && arrived[k]) {
    // This runs under the same receive lease that assigned and copied the prefix.
    if (k == arrival::cursor.k && arrived[k] == arrival::cursor.index)
      atomicCAS(&ingress_auth_start[k], 0ull, arrival::cursor.position - arrival::cursor.index + 1);
    if (k != arrival::cursor.k || arrived[k] == arrival::widths[k])
      atomicCAS(&ingress_auth_closed[k], 0ull, static_cast<unsigned long long>(now_ns()));
  }
#endif
  __threadfence();
  atomicExch(&received_prefix[k],prefix[k]);
  atomicExch(&received_count[k],arrived[k]);
}
#endif

TC_FN bool assemble_order(uint32_t k, uint32_t index, uint32_t offset,
                          const uint8_t* request, uint32_t bytes) {
  if (k>=state.count || index>=state.counts[k] || bytes<auth::HEADER_BYTES ||
      bytes>auth::MAX_REQUEST_BYTES || !source_claim(k)) return false;
  const uint32_t count=state.counts[k], size=state.sizes[k], header=batch::BODY_HEAD+8*count;
  const uint64_t end=uint64_t(offset)+4+bytes;
  if (offset<header || end>size || (!index && offset!=header) || (index+1==count && end!=size)) return false;
  auto* body=ingress+state.offsets[k];
  if (state.source_slots && k >= state.source_slots && !arrived[k]) {
    auth::write32(body, batch::BODY_KEPT);
    auth::write32(body + 4, count);
    if (fixed_layout[k]) {
      auto* offs = body + batch::BODY_HEAD;
      for (uint32_t i = 0; i < count; ++i) {
        auth::write32(offs + 4 * i, header + i * STRIDE);
        auth::write32(offs + 4 * (count + i), i);
      }
    }
  }
  auto* offsets=body+batch::BODY_HEAD;
  uint32_t previous=auth::read32(offsets+4*index);
  if (fixed_layout[k]) {
    if (offset!=previous || bytes!=TRADE_BYTES || auth::read32(request+64)!=auth::TRADE)
      return false;
    if (!(present[k][index/32] & (1u<<(index%32)))) previous=0;
  }
  if (previous) {
    if (offset!=previous || bytes!=auth::read32(body+offset) ||
        !auth::equal(body+offset+4,request,bytes)) return false;
    ++duplicate;
    return true;
  }
  if (!fixed_layout[k] && index) {
    const uint32_t left=auth::read32(offsets+4*(index-1));
    if (left && uint64_t(left)+4+auth::read32(body+left)!=offset) return false;
  }
  if (!fixed_layout[k] && index+1<count) {
    const uint32_t right=auth::read32(offsets+4*(index+1));
    if (right && end!=right) return false;
  }
  auth::write32(body+offset,bytes);
  net::wide_copy(body+offset+4,request,bytes);
  if (!fixed_layout[k]) {
    auth::write32(offsets+4*index,offset);
    auth::write32(offsets+4*(count+index),index);
  }
  auto& have=present[k];
  auto& next=prefix[k];
#if TC_OPEN_CLIENTS
  open_clients::note(k,index,open_clients::sender);
#endif
  have[index/32] |= 1u<<(index%32);
  while (next<count && (have[next/32] & (1u<<(next%32)))) ++next;
  if (++arrived[k]==count && timing) ingress_ready_at[k]=now_ns();
  ++accepted;
#if TC_CB_TERM_API_GRID_RX
  if (grid_rx_enabled) {
    publish_arrivals(k);
    if (gap_retry_ns) publish_gap_witness(k, index + 1);
  }
#endif
  return true;
}

#if TC_CB_TERM_ARRIVAL
TC_FN bool assemble_arrival(const transport::Fragment& frame);
#endif
TC_FN bool assemble(const transport::Fragment& frame) {
  const uint8_t order[16]="TC/api-order/v1", batch[16]="TC/api-batch/v1";
  if (frame.index || frame.total!=frame.length || frame.length<BATCH_HEADER) return false;
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) return assemble_arrival(frame);  // positions by arrival, not by the client
#endif
  const auto* message=frame.payload;
  if (auth::equal(message, COMPACT_TAG, sizeof(COMPACT_TAG))) return assemble_compact(frame);
  const uint32_t k=auth::read32(message+16), at=auth::read32(message+20), offset=auth::read32(message+24);
  if (auth::equal(message,order,sizeof(order))) {
    return frame.length>=api::HEADER && auth::read32(message+28)==frame.length-api::HEADER &&
           assemble_order(k,at,offset,message+api::HEADER,frame.length-api::HEADER);
  }
  const uint32_t first=at&0xffff, count=at>>16;
  if (!auth::equal(message,batch,sizeof(batch)) || !count || count>BATCH_MAX ||
      frame.length!=BATCH_HEADER+count*TRADE_BYTES || k>=state.count ||
      first+count>state.counts[k] || uint64_t(offset)+count*STRIDE>state.sizes[k]) return false;
  // Grouping saves UDP packet overhead. Each exact signed request still names
  // its own slot and gets its own committed result and latency observation.
  for (uint32_t i=0; i<count; ++i) {
    const auto* request=message+BATCH_HEADER+i*TRADE_BYTES;
    if (auth::read32(request+64)!=auth::TRADE ||
        !assemble_order(k,first+i,offset+i*STRIDE,request,TRADE_BYTES)) return false;
  }
  return true;
}

TC_FN bool receive_repair(const transport::Fragment& frame) {
  if (frame.index || frame.total!=api::HEADER || frame.length!=api::HEADER) return false;
  const auto* p=frame.payload;
  const uint32_t k=auth::read32(p+16), first=auth::read32(p+20), mask=auth::read32(p+24);
  const uint32_t floor=auth::read32(p+28), released=min(atomicAdd(&outbox->released,0u),live.verified_commit);
  __threadfence();
  // The fragment identity names the first signed request of this committed
  // range, including its signed genesis. The final token names the last range.
#if TC_CB_TERM_ARRIVAL
  // Stage B: the ranges in use end where the run ended (live.count drops to them; spares stay unused).
  const uint32_t in_use=arrival::close_mode ? atomicAdd(&live.count,0u) : state.count;
  if (k==in_use) {
#else
  if (k==state.count) {
#endif
    // The proof row is in range k-1-back (bits 24-31 of `first`; the rest zero): the last range, or, since the
    // leader chooses the term's end, the
    // asker's own last range when other clients' ranges (or replies the asker never got) follow it.
#if TC_OPEN_CLIENTS
    // Not from a client: any client holding a row could end repairs for every other client and finish the term
    // before they have their replies. An open leader's repairs end only by the operator (the host's driver, on the
    // gateway's word: tc_term_funded_api_repair_finish), once the term has really ended.
    ++repair_tokens_refused;
    return false;
#endif
    const uint32_t back=first>>24;
    if (!k || back>=k || released!=k || floor!=k || (first&0xffffffu) || mask) return false;
    const uint32_t proof=k-1-back;
    if (!repair_slot_valid(proof)) return false;
    if (!auth::equal(frame.id,repair_records[repair_records_at(proof)].request,32)) return false;
    repair_complete=true;
    repair_floor=k;
    return true;
  }
#if TC_CB_TERM_ARRIVAL
  // Stage B: the client cannot name a range's first
  // request when it lost that range's first reply datagram, nor its width when it lost every reply of
  // it. The probe then names a row it holds (bits 10-23 of `first`) of this range or, with bit 24, of
  // the range before; a mask beyond the range's frames is clipped (a client that does not know the
  // width asks for the first word). The authentication is that row's signed identity, as before.
  if (arrival::close_mode) {
    const uint32_t frame_first=first&0x3ff, row=(first>>10)&0x3fff, previous=repair_back(first);
    if (repair_complete || floor>k || k<repair_floor || k>=released || !mask || (frame_first&31) ||
        previous==UINT32_MAX || previous>k) return false;
    const uint32_t source=k-previous;
    if (!repair_slot_valid(source) || !repair_slot_valid(k) || row>=repair_count(source) ||
        !repair_asker_holds(source,row) ||
        !auth::equal(frame.id,repair_records[repair_records_at(source)+row].request,32)) return false;
    const uint32_t frames=(repair_count(k)+result_packet_rows()-1)/result_packet_rows();
    if (frame_first>=frames) return false;
    const uint32_t clipped=frames-frame_first<32 ? mask&((1u<<(frames-frame_first))-1) : mask;
    if (!clipped) return false;
    repair_raise_floor(floor);
    for (uint32_t bits=clipped; bits && repair_enqueue(k,frame_first+__ffs(bits)-1); bits&=bits-1) {}
    return true;
  }
#endif
  if (repair_complete || floor>k || k<repair_floor || k>=released || !mask ||
      (first&31) || !repair_slot_valid(k) || !repair_asker_holds(k,0) ||
      !auth::equal(frame.id,repair_records[repair_records_at(k)].request,32)) return false;
  const uint32_t frames=(repair_count(k)+result_packet_rows()-1)/result_packet_rows();
  if (first>=frames || (frames-first<32 && (mask>>(frames-first)))) return false;
  repair_raise_floor(floor);
  for (uint32_t bits=mask; bits && repair_enqueue(k,first+__ffs(bits)-1); bits&=bits-1) {}
  return true;
}

TC_FN void receive(const uint4& header) {
  auto& e=endpoints[0];
  const auto& peer=e.wire.peers[api::ID-1];
  constexpr uint32_t payload=transport::FRAME_HEADER+transport::HEADER_BYTES;
  const uint8_t tag[]="TC/api-repair/v1";
  const bool repair=repair_records && header.x>=payload+16 && auth::equal(e.frame.bytes+payload,tag,16);
  transport::Fragment frame{};
  if (!api_sender(peer,header.z,header.w)) {
    if (repair) ++repair_rejected;
    ++strays;
    return;
  }
#if TC_OPEN_CLIENTS
  open_clients::sender=open_clients::client(header.z,header.w);
#endif
  const bool decoded=transport::decode(e.frame,header.x,api::ID,1,frame);
  if (repair) {
    if (decoded && receive_repair(frame)) ++repair_accepted;
    else ++repair_rejected;
    return;
  }
#if TC_CB_TERM_ARRIVAL && TC_CB_TERM_ARRIVAL_MIXED && TC_CB_TERM_MIXED_LEASE_CLOSE && TC_CB_TERM_MIXED_RETAIN_HEAD
  if (!decoded || !assemble(frame)) ++malformed;  // outside input: counted, dropped
  if (!arrival::retain_head || (!live.error && arrival::head_disposition() == arrival::HeadDisposition::consumed
#if TC_CB_EDGE_SIGNATURE
      && !(edge::enabled() && edge::blocked)
#endif
      )) ++received_packets;
#else
  ++received_packets;
  if (!decoded || !assemble(frame)) ++malformed;  // outside input: counted, dropped
#endif
}

TC_FN void response_header(uint8_t* packet, uint32_t k, uint32_t first, uint32_t count, uint32_t shift) {
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
  constexpr char full[]="TC/api-result/v1", compact[]="TC/api-result/v2", body_bound[]="TC/api-result/v4";
  constexpr char prefixed[]="TC/api-result/v5";
  static_assert(sizeof(full)==17 && sizeof(compact)==17 && sizeof(body_bound)==17 && sizeof(prefixed)==17);
  const char* domain=reply_format==3 ? prefixed : reply_format==2 ? body_bound : reply_format==1 ? compact : full;
  for (uint32_t i=0; i<16; ++i) packet[i]=domain[i];
#else
  constexpr char full[]="TC/api-result/v1", compact[]="TC/api-result/v2", body_bound[]="TC/api-result/v4";
  static_assert(sizeof(full)==17 && sizeof(compact)==17 && sizeof(body_bound)==17);
  const char* domain=reply_format==2 ? body_bound : reply_format==1 ? compact : full;
  for (uint32_t i=0; i<16; ++i) packet[i]=domain[i];
#endif
  auth::write32(packet+16,k);
  auth::write32(packet+20,first);
  auth::write32(packet+24,count);
#if TC_CB_TERM_ARRIVAL
  // Stage B: the range's width (a client cannot know where an early-closed range ends).
  auth::write32(packet+28,arrival::close_mode ? range_count(k) : 0);
#else
  auth::write32(packet+28,0);
#endif
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
  if (reply_format==3) auth::write64(packet+api::HEADER,range_begin(k));  // the range's first position
#endif
#if TC_REFUSAL_MUTANT==2  // broken build (fix-refusal selftest): the stated shift leaves the refusals out
  shift=0;
#endif
  auth::write32(packet+result_shift_offset(),shift);
}

TC_FN uint32_t next_result_count(uint32_t k) {
  if (k>=atomicAdd(&outbox->produced,0u)) return 0;
  if (!result_cert::reply_ready(k)) return 0;  // decision 3: a reply leaves only with its range's certificate
#if TC_CB_TERM_LIVE_MAILBOX
  // The worker can finish before the local archive. Keep its exact prepared
  // results private until the ordinary checked and durable COMMIT cursor.
  if (speculative_commit_mailbox && k>=live.verified_commit) {
    if (k>=speculative_reply_hold_tip) {
      speculative_reply_hold_tip=k+1;
      ++speculative_reply_holds;
    }
    return 0;
  }
#endif
  __threadfence();
  const uint32_t count=outbox->ranges[k%api::OUTBOX_SLOTS].count;
  if (k>=live.verified_commit || k>=state.count || count!=state.counts[k] || next_response>=count) {
    live.error=72;
    return 0;
  }
  return count;
}

TC_FN uint32_t standalone_reply_count(uint32_t k) {
  const uint32_t checked = ReplyCredit(reply_credit).load(cuda::memory_order_acquire);
  if (k >= checked || k >= atomicAdd(&outbox->produced,0u)) return 0;
  if (!result_cert::reply_ready(k)) return 0;  // decision 3: a reply leaves only with its range's certificate
  __threadfence();
  const uint32_t count = outbox->ranges[k % api::OUTBOX_SLOTS].count;
  if (k >= state.count || count != state.counts[k] || next_response >= count) {
    atomicCAS(&reply_error,0u,72u);
    return 0;
  }
  return count;
}

TC_FN void responses_queued(uint32_t k, uint32_t total, uint32_t records, uint32_t frames) {
  enqueued_packets+=frames;
  if (timing && !next_response) first_response_at[k]=now_ns();
  sent+=records;
  next_response+=records;
  if (next_response==total) {
    if (timing) last_response_at[k]=now_ns();
    next_response=0;
    __threadfence();
    atomicExch(&outbox->released,k+1);
#if TC_CB_TERM_LIVE_MAILBOX
    execution_notice::signal(execution_notice::API_ROOM, uint64_t(k) + 1);
#endif
  }
}

// `shift`: refusals before this datagram's first row; `refused` (when given) gets the refusals in it.
// `to` (open clients): the client it goes to; 0, the registered client (peer slot 5).
TC_FN bool put_result(uint32_t k,uint32_t first,uint32_t count,const api::Result* records,
                      const uint8_t* body_root,uint32_t shift,uint32_t* refused=nullptr,uint64_t to=0) {
  auto& e=endpoints[0];
  const auto& peer=e.wire.peers[api::ID-1];
  const uint8_t id[32]={};
  uint32_t length=0, seen=0;
  response_header(e.packet,k,first,count,shift);
  if (reply_format) {
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
    const uint32_t bytes=result_record_bytes(), head=result_packet_header();
    if (reply_format==2) copy32(e.packet+api::HEADER,body_root);
    for (uint32_t i=0;i<count;++i) {
      if (!wire_result_fits(records[i],k,first+i,shift+seen)) { live.error=95; return false; }
      seen+=refused_row(records[i]);
      for (uint32_t word=0;word<bytes/4;++word)
        auth::write32(e.packet+head+i*bytes+4*word,wire_word(records[i],word));
#else
    const uint32_t bytes=result_record_bytes(), head=result_packet_header();
    const uint32_t offset=reply_format==2 ? 10 : 0;
    if (reply_format==2) copy32(e.packet+api::HEADER,body_root);
    for (uint32_t i=0;i<count;++i) {
      if (!wire_result_fits(records[i],k,first+i,shift+seen)) { live.error=95; return false; }
      seen+=refused_row(records[i]);
      for (uint32_t word=0;word<bytes/4;++word)
        auth::write32(e.packet+head+i*bytes+4*word,result_word(records[i],offset+word));
#endif
    }
  } else {
    for (uint32_t i=0;i<count;++i) seen+=refused_row(records[i]);
    net::wide_copy(e.packet+result_packet_header(),reinterpret_cast<const uint8_t*>(records),count*sizeof(api::Result));
  }
  if (refused) *refused=seen;
  return transport::encode(e.frame,e.packet,result_packet_header()+count*result_record_bytes(),id,0,1,api::ID,length) &&
      bridge::put(e.wire,e.produced,e.tail_seen,e.frame,length,1,to ? open_clients::client_addr(to) : peer.addr,
                  to ? open_clients::client_port(to) : peer.port[1]);
}
#if TC_CB_TERM_RANGE_RING
// The range ring's refusal (core_b_external_api_receive.cuh assemble_arrival: the open range has no room yet, and the
// datagram is dropped). A reply for that refusal ("A reply for every refusal"): the dropped
// datagram's client gets TC/api-busy/v1 (busy::code, the datagram's fragment identity) so it can send it again at
// once instead of waiting for a reply that never comes. The receiver queues it; the transmit owner sends it.
namespace busy {
constexpr uint32_t CODE = 18;  // BUSY: after auth.cuh's ACCOUNT_TAKEN (17); the leader's own, never an engine row
constexpr uint32_t QUEUE = 1024, BYTES = 64;
struct Item { uint8_t id[32]; uint64_t to; uint32_t k, requests; };
__device__ Item queue[QUEUE];
__device__ unsigned long long head, tail, queued, dropped, sent;
TC_FN void push(const uint8_t id[32], uint64_t to, uint32_t k, uint32_t requests) {
  if (head - *reinterpret_cast<volatile unsigned long long*>(&tail) >= QUEUE) { ++dropped; return; }
  auto& item = queue[head % QUEUE];
  for (uint32_t i = 0; i < 32; ++i) item.id[i] = id[i];
  item.to = to; item.k = k; item.requests = requests;
  __threadfence();
  atomicExch(&head, head + 1);
  ++queued;
}
}  // namespace busy
// The queued BUSY replies, by the transmit owner (thread 0): TC/api-busy/v1 (16, zero padded) | code u32 (busy::CODE)
// | requests u32 (in the dropped datagram) | the dropped datagram's fragment identity 32 | k u32 (the range it waited
// for) | 0 u32 | 0 u64, to its client (open clients) or to the registered client. A full ring leaves the rest queued.
TC_FN void transmit_busy(TxEndpoint& e, transport::Frame& frame) {
  const auto& peer = e.wire.peers[api::ID-1];
  const uint8_t tag[16] = "TC/api-busy/v1";
  for (uint32_t i = 0; i < response_frame_budget; ++i) {
    const unsigned long long t = busy::tail;
    if (t == *reinterpret_cast<volatile unsigned long long*>(&busy::head)) return;
    __threadfence();
    const auto& item = busy::queue[t % busy::QUEUE];
    uint8_t payload[busy::BYTES] = {};
    for (uint32_t j = 0; j < 16; ++j) payload[j] = tag[j];
    auth::write32(payload + 16, busy::CODE); auth::write32(payload + 20, item.requests);
    for (uint32_t j = 0; j < 32; ++j) payload[24 + j] = item.id[j];
    auth::write32(payload + 56, item.k);
    const uint8_t id[32] = {};
    uint32_t length = 0;
    if (!transport::encode(frame, payload, busy::BYTES, id, 0, 1, api::ID, length)) return;
#if TC_OPEN_CLIENTS
    const uint32_t addr = item.to ? open_clients::client_addr(item.to) : peer.addr;
    const uint16_t port = item.to ? open_clients::client_port(item.to) : peer.port[1];
#else
    const uint32_t addr = peer.addr; const uint16_t port = peer.port[1];
#endif
    if (!bridge::put(e.wire, e.produced, e.tail_seen, frame, length, 1, addr, port)) return;
    atomicExch(&busy::tail, t + 1);
    ++busy::sent;
  }
}
extern "C" __global__ void tc_term_busy_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = busy::queued; out[1] = busy::sent; out[2] = busy::dropped;
}
#endif
#if TC_CB_ROW_PROOFS
#include "core_b_external_api_proofs_tx.cuh"  // row proofs
#endif
#if TC_OPEN_CLIENTS
#include "core_b_external_api_clients_tx.cuh"
#endif

TC_FN void transmit_repair() {
  if (!repair_records || repair_complete) return;
  uint32_t certified_range=UINT32_MAX;
#if TC_OPEN_CLIENTS
  uint64_t certified_to=0;
#endif
  for (uint32_t i=0; i<REPAIR_BUDGET && repair_tail!=repair_head; ++i) {
    const auto item=repair_queue[repair_tail&(REPAIR_QUEUE-1)];
    const uint32_t k=uint32_t(item/FRAMES_PER_RANGE), index=uint32_t(item%FRAMES_PER_RANGE);
    auto& pending=repair_pending[repair_row(k)][index];
    if (k>=repair_floor && repair_slot_valid(k)) {
      const uint32_t first=index*result_packet_rows(), count=min(result_packet_rows(),repair_count(k)-first);
      const auto* root=repair_group_roots+32*(repair_groups_at(k)+first/api::BODY_REPLY_ROWS);
#if TC_OPEN_CLIENTS
      // Open clients: the asker gets the certificate (once a repair turn for each asker) and its own rows.
      const uint64_t asker=open_clients::repair_to[repair_tail&(REPAIR_QUEUE-1)];
#if TC_CB_TERM_LIVE_MAILBOX
      // (Range ring: a range whose certificate slot a newer range took goes without it.)
      if (result_cert::enabled && result_cert::certified(k) && (certified_range!=k || certified_to!=asker)) {
        if (!result_cert::put_api_certificate(endpoints[0],endpoints[0].frame,k,0,asker)) break;
        certified_range=k;
        certified_to=asker;
        ++result_cert::counts[result_cert::CERT_REPAIRED];
      }
#endif
#if TC_CB_ROW_PROOFS
      if (!repair_proofs(endpoints[0],endpoints[0].frame,k,first,count,asker)) break;
#endif
      if (!put_replies(k,first,count,repair_records+repair_records_at(k)+first,root,repair_shift[repair_row(k)][index],nullptr,
                       asker)) break;
      open_clients::mark_rows(k,index,asker,false);  // answered: the asker may ask for these rows again
#else
#if TC_CB_TERM_LIVE_MAILBOX
      // Decision 3: a repaired range's certificate goes again with its frames (once a repair turn).
      if (result_cert::enabled && result_cert::certified(k) && certified_range!=k) {
        if (!result_cert::put_api_certificate(endpoints[0],endpoints[0].frame,k,0)) break;
        certified_range=k;
        ++result_cert::counts[result_cert::CERT_REPAIRED];
      }
#endif
#if TC_CB_ROW_PROOFS
      if (!repair_proofs(endpoints[0],endpoints[0].frame,k,first,count,0)) break;
#endif
      if (!put_result(k,first,count,repair_records+repair_records_at(k)+first,root,repair_shift[repair_row(k)][index])) break;
#endif
      ++repair_replayed;
    }
    pending=0;
    ++repair_tail;
  }
}

#if TC_CB_EDGE_SIGNATURE
// Only the owner of this TX ring consumes the SPSC refusal queue. A full ring
// leaves the notification pending for the next turn.
TC_FN bool transmit_edge_row(TxEndpoint& e, transport::Frame& frame, const edge::Refusal& row,
                             [[maybe_unused]] uint64_t sequence) {
  constexpr uint8_t tag[16] = "TC/api-deny/v1";
  const auto& peer = e.wire.peers[api::ID-1];
  uint8_t payload[68], id[32];
  for (uint32_t j = 0; j < 16; ++j) payload[j] = tag[j];
  uint32_t bytes = 60;
#if TC_CB_EDGE_RELIABLE_DENIAL
  if (edge::reliable) {
    payload[13] = '2';
    auth::write64(payload + 60, sequence);
    bytes = 68;
  }
#endif
  auth::write32(payload + 16, uint32_t(auth::BAD_SIGNATURE));
  auth::write64(payload + 20, row.cookie);
  copy32(payload + 28, row.request);
  transport::message_id(payload, bytes, id);
  uint32_t length = 0;
  return transport::encode(frame, payload, bytes, id, 0, 1, api::ID, length) &&
         bridge::put(e.wire, e.produced, e.tail_seen, frame, length, 1, peer.addr, peer.port[1]);
}

TC_FN void transmit_edge_refusals(TxEndpoint& e, transport::Frame& frame) {
  edge::Refusal row;
  for (uint32_t i = 0; i < response_frame_budget && edge::peek(row); ++i) {
    const auto sequence = edge::Counter(edge::tail).load(cuda::memory_order_relaxed) + 1;
#if TC_CB_EDGE_RELIABLE_DENIAL
    if (edge::reliable && edge::test_drop) {
      edge::test_drop = 0;
      edge::Counter(edge::dropped).fetch_add(1, cuda::memory_order_relaxed);
      edge::pop();
      continue;
    }
#endif
    if (!transmit_edge_row(e, frame, row, sequence)) break;
    edge::pop();
  }
#if TC_CB_EDGE_RELIABLE_DENIAL
  if (!edge::reliable) return;
  edge::retire_acknowledged();
  const auto first = edge::Counter(edge::retired).load(cuda::memory_order_relaxed);
  const auto stop = edge::Counter(edge::tail).load(cuda::memory_order_relaxed);
  if (first == stop) { edge::retry_at = 0; return; }
  const auto now = now_ns();
  constexpr uint64_t interval = 20000000;
  if (!edge::retry_at) edge::retry_at = now + interval;
  if (now < edge::retry_at) return;
  auto retry = max(edge::retry_cursor, uint64_t(first));
  for (uint32_t i = 0; i < min(response_frame_budget, 64u) && retry < stop; ++i, ++retry) {
    const auto index = retry % edge::OUTBOX_CAPACITY;
    if (edge::Counter(edge::delivery_state[index]).load(cuda::memory_order_acquire) !=
        edge::token(retry, edge::READY)) continue;
    // This TX owner neither retires nor releases the slot during a send.
    if (!transmit_edge_row(e, frame, edge::outbox[index], retry + 1)) break;
    edge::Counter(edge::retries).fetch_add(1, cuda::memory_order_relaxed);
  }
  edge::retry_cursor = retry == stop ? first : retry;
  if (retry == stop) edge::retry_at = now + interval;
#endif
}

#endif

TC_FN void transmit() {
  if (!outbox || !ingress || live.who) return;
#if TC_CB_TERM_RANGE_RING
  if (placement_bounded()) transmit_busy(endpoints[0],endpoints[0].frame);
#endif
#if TC_CB_EDGE_SIGNATURE
  if (edge::enabled() && !reply_endpoint.wire.out_capacity)
    transmit_edge_refusals(endpoints[0], endpoints[0].frame);
#endif
  const uint32_t budget=response_frame_budget;
  for (uint32_t limit=0; limit<budget; ++limit) {
    const uint32_t k=outbox->released, total=next_result_count(k);
    if (!total) break;
    const auto& result=outbox->ranges[k%api::OUTBOX_SLOTS];
    const uint32_t remaining=total-next_response;
    const uint32_t count=remaining<result_packet_rows() ? remaining : result_packet_rows();
    const auto* records=result.records+next_response;
    const uint32_t group=next_response/api::BODY_REPLY_ROWS;
    const auto* root=result.body_groups[group];
    const uint32_t shift=reply_refused;
    uint32_t refused=0;
#if TC_OPEN_CLIENTS
#if TC_CB_TERM_LIVE_MAILBOX
    if (!next_response && !lead_with_certificates(endpoints[0],endpoints[0].frame,k,0)) break;
#endif
#if TC_CB_ROW_PROOFS
    if (!next_response && !lead_with_proofs(endpoints[0],endpoints[0].frame,k,0)) break;
#endif
    if (!put_replies(k,next_response,count,records,root,shift,&refused,0)) break;
#else
#if TC_CB_TERM_LIVE_MAILBOX
    if (!next_response && !result_cert::lead_with_certificate(endpoints[0],endpoints[0].frame,k,0)) break;
#endif
#if TC_CB_ROW_PROOFS
    if (!next_response && !lead_with_proofs(endpoints[0],endpoints[0].frame,k,0)) break;
#endif
    if (!put_result(k,next_response,count,records,root,shift,&refused)) break;
#endif
    if (repair_records) {
      repair_own(k);
      net::wide_copy(reinterpret_cast<uint8_t*>(repair_records+repair_records_at(k)+next_response),
                     reinterpret_cast<const uint8_t*>(records),count*sizeof(api::Result));
      if (reply_format==2) copy32(repair_group_roots+32*(repair_groups_at(k)+group),root);
      repair_shift[repair_row(k)][next_response/result_packet_rows()]=shift;
    }
    reply_refused=shift+refused;
    responses_queued(k,total,count,1);
  }
  if (!live.error) transmit_repair();
}

#if TC_CB_TERM_API_GRID_RX
// One warp queries independent 32-order words and emits a single notice.
// The first incomplete range remains the only target of a repair turn.
TC_FN void transmit_ingress_gap_union() {
  constexpr uint32_t FULL = 0xffffffffu;
#if TC_CB_TERM_ARRIVAL
  if (arrival::enabled) return;  // no position can be missing: placement is by arrival
#endif
  auto& e = endpoints[0];
  const uint32_t lane = threadIdx.x & 31u;
  uint32_t range = 0, first = 0, high = 0;
  uint64_t stamp = 0;
  if (!lane) {
    stamp = now_ns();
    range = live.published;
    if (range && range < state.count && fixed_layout[range] && stamp - gap_last_ns >= gap_retry_ns) {
      first = atomicAdd(&received_prefix[range], 0u);
      const uint64_t witness = GapWitness(gap_witness).load(cuda::memory_order_acquire);
      const uint32_t latest = uint32_t(witness >> 32);
      high = latest > range ? state.counts[range] : latest == range ? uint32_t(witness) : 0;
    }
  }
  range = __shfl_sync(FULL, range, 0);
  first = __shfl_sync(FULL, first, 0);
  high = __shfl_sync(FULL, high, 0);
  if (first >= high) return;
  const uint32_t base = first & ~31u;
  const uint32_t words = min(32u, (high - base + 31) / 32);
  uint32_t missing = 0;
  if (lane < words) {
    const uint32_t upper = min(32u, high - base - 32 * lane);
    const uint32_t lower = lane ? 0 : first - base;
    const uint32_t valid = (FULL << lower) & (FULL >> (32 - upper));
    missing = valid & ~atomicAdd(&present[range][base/32 + lane], 0u);
  }
  const uint32_t needed = __reduce_add_sync(FULL, uint32_t(__popc(missing)));
  if (!needed) return;
  if (lane < words) auth::write32(e.packet + api::HEADER + 4*lane, missing);
  __syncwarp();
  if (!lane) {
    const char tag[] = "TC/api-gap/v2";
    for (uint32_t i = 0; i < 16; ++i) e.packet[i] = i < sizeof(tag) ? tag[i] : 0;
    auth::write32(e.packet + 16, range);
    auth::write32(e.packet + 20, base);
    auth::write32(e.packet + 24, words);
    auth::write32(e.packet + 28, 0);
    const uint32_t size = api::HEADER + 4*words;
    uint32_t length;
    uint8_t id[32];
    transport::message_id(e.packet, size, id);
    const auto& peer = e.wire.peers[api::ID-1];
    if (transport::encode(e.frame, e.packet, size, id, 0, 1, api::ID, length) &&
        bridge::put(e.wire, e.produced, e.tail_seen, e.frame, length, 1, peer.addr, peer.port[1])) {
      gap_last_ns = stamp;
      ++gap_probes;
      gap_requested_orders += needed;
    }
  }
}
#endif

// One source CTA owns the ring during this phase. Each warp packs one
// datagram, then rank zero exposes the complete wave to the byte bridge.
template<uint32_t Warps, bool Detached = false>
__device__ void transmit_cooperative(transport::Frame (&frames)[Warps]) {
  if (!outbox || !ingress || live.who) return;
  if constexpr (!Detached) {
    if (live.error) return;
    if (reply_endpoint.wire.out_capacity) {
#if TC_CB_TERM_API_GRID_RX
      if (threadIdx.x < 32 && gap_retry_ns) transmit_ingress_gap_union();
#endif
      if (!threadIdx.x) transmit_repair();
      return;
    }
  }
#if TC_OPEN_CLIENTS
  transmit_split<Warps, Detached>(frames);  // one datagram per client run (core_b_external_api_clients_tx.cuh)
  return;
#endif
  auto& e=Detached ? reply_endpoint : static_cast<TxEndpoint&>(endpoints[0]);
  auto& error=Detached ? reply_error : live.error;
  const auto& peer=e.wire.peers[api::ID-1];
  const uint32_t warp=threadIdx.x/32, lane=threadIdx.x%32;
#if TC_CB_TERM_RANGE_RING
  if (placement_bounded() && !threadIdx.x) transmit_busy(e,frames[0]);
  __syncthreads();
#endif
#if TC_CB_EDGE_SIGNATURE
  if (edge::enabled()) {
    if (!threadIdx.x) transmit_edge_refusals(e, frames[0]);
    __syncthreads();
  }
#endif
  __shared__ uint32_t range, total, planned;
  __shared__ uint32_t refused_in[Warps];  // refusals in each datagram of the wave
  const uint32_t budget=response_frame_budget;
  for (uint32_t posted=0; posted<budget;) {
    if (!threadIdx.x) {
      range=outbox->released;
      total=Detached ? standalone_reply_count(range) : next_result_count(range);
      planned=0;
#if TC_CB_TERM_LIVE_MAILBOX
      // Decision 3: the range's certificate leaves before its first reply datagram.
      if (total && !next_response && !result_cert::lead_with_certificate(e,frames[0],range,Detached ? 1 : 0)) total=0;
#endif
    }
#if TC_CB_ROW_PROOFS
    // Row proofs: the range's batches before its first reply datagram, a part a warp (core_b_external_api_proofs_tx.cuh).
    __syncthreads();
    if (total && !next_response && !send_proof_waves<Warps>(e,frames,range,Detached ? 1 : 0)) {
      if (!threadIdx.x) total=0;
    }
    __syncthreads();
#endif
    if (!threadIdx.x) {
      if (total) {
        if (e.produced-e.tail_seen+Warps>e.wire.out_capacity)
          e.tail_seen=bridge::load_volatile(e.wire.out_tail);
        const uint64_t pending=e.produced-e.tail_seen;
        const uint64_t room=pending<e.wire.out_capacity ? e.wire.out_capacity-pending : 0;
        if (!room) tc_tx_hold(3);  // section 12.11
        const uint32_t wanted=(total-next_response+result_packet_rows()-1)/result_packet_rows();
        planned=min(min(Warps,uint32_t(room)),min(wanted,budget-posted));
        if (planned && repair_records) repair_own(range);  // once, before the warps write the range's repair slot
      }
    }
    __syncthreads();
    const uint32_t wave=planned;
    if (!wave) break;
    if (warp<wave) {  // each datagram's refusals first: a datagram's shift counts those before it in the wave
      const uint32_t first=next_response+warp*result_packet_rows();
      const uint32_t count=min(result_packet_rows(),total-first);
      const auto& rows=outbox->ranges[range%api::OUTBOX_SLOTS].records;
      const uint32_t mask=__ballot_sync(0xffffffffu,lane<count && refused_row(rows[first+lane]));
      if (!lane) refused_in[warp]=__popc(mask);
    }
    __syncthreads();
    if (warp<wave) {
      auto& frame=frames[warp];
      const uint32_t first=next_response+warp*result_packet_rows();
      const uint32_t count=min(result_packet_rows(),total-first);
      uint32_t shift=reply_refused;
      for (uint32_t w=0; w<warp; ++w) shift+=refused_in[w];
      const uint32_t row_words=result_record_bytes()/4, body_bytes=count*result_record_bytes();
      const uint32_t packet_header=result_packet_header();
      constexpr uint32_t HEAD=transport::FRAME_HEADER+transport::HEADER_BYTES;
      uint32_t length=0;
      if (!lane) {
        const uint8_t id[32]={};
        transport::encode_header(frame,packet_header+body_bytes,id,0,1,api::ID,length);
        response_header(frame.bytes+HEAD,range,first,count,shift);
      }
      length=__shfl_sync(0xffffffff,length,0);
      const auto& result=outbox->ranges[range%api::OUTBOX_SLOTS];
      const auto* payload=reinterpret_cast<const uint8_t*>(result.records+first);
      auto* cache=repair_records ? reinterpret_cast<uint8_t*>(repair_records+repair_records_at(range)+first) : nullptr;
      if (cache && !lane) repair_shift[repair_row(range)][first/result_packet_rows()]=shift;
      if (reply_format) {
        const auto* rows=result.records+first;
        const uint32_t refused=__ballot_sync(0xffffffffu,lane<count && refused_row(rows[lane]));
        const bool fits=lane>=count ||
            wire_result_fits(rows[lane],range,first+lane,shift+__popc(refused&((1u<<lane)-1)));
        if (!__all_sync(0xffffffffu,fits) && !lane) atomicCAS(&error,0u,95u);
        if (reply_format==2) {
          const uint32_t group=first/api::BODY_REPLY_ROWS;
          const uint8_t digest=result.body_groups[group][lane];
          frame.bytes[HEAD+api::HEADER+lane]=digest;
          if (cache) repair_group_roots[32*(repair_groups_at(range)+group)+lane]=digest;
        }
#if TC_CB_TERM_ARRIVAL  // reply format 3 (identity prefixed); without the switch, the trunk's formats 0-2
        for (uint32_t i=lane;i<count*row_words;i+=32)
          auth::write32(frame.bytes+HEAD+packet_header+4*i,wire_word(rows[i/row_words],i%row_words));
#else
        const uint32_t offset=reply_format==2 ? 10 : 0;
        for (uint32_t i=lane;i<count*row_words;i+=32)
          auth::write32(frame.bytes+HEAD+packet_header+4*i,
                       result_word(rows[i/row_words],offset+i%row_words));
#endif
        if (cache)
          for (uint32_t i=lane;i<count*sizeof(api::Result);i+=32) cache[i]=payload[i];
      } else {
        for (uint32_t i=lane; i<body_bytes; i+=32) {
          const uint8_t value=payload[i];
          frame.bytes[HEAD+packet_header+i]=value;
          if (cache) cache[i]=value;
        }
      }
      if (length+lane<((length+15)&~15u)) frame.bytes[length+lane]=0;
      __syncwarp();
      auto& record=reinterpret_cast<tc_wire_record*>(e.wire.out_records)[
          (e.produced+warp)&(e.wire.out_capacity-1)];
      auto* dst=reinterpret_cast<uint4*>(record.bytes);
      const auto* src=reinterpret_cast<const uint4*>(frame.bytes);
      for (uint32_t i=lane; i<(length+15)/16; i+=32) dst[i]=src[i];
      if (!lane) {
        record.length=length; record.lane=1; record.pad0=0;
        record.addr=peer.addr; record.port=peer.port[1]; record.pad1=0;
      }
      __threadfence_system();
    }
    __syncthreads();
    if (error) return;
    if (!threadIdx.x) {
      for (uint32_t w=0; w<wave; ++w) reply_refused+=refused_in[w];
      e.produced+=wave;
      __threadfence_system();
      bridge::store_volatile(e.wire.out_head,e.produced);
      responses_queued(range,total,min(total-next_response,wave*result_packet_rows()),wave);
    }
    posted+=wave;
  }
  if constexpr (!Detached) {
#if TC_CB_TERM_API_GRID_RX
    if (threadIdx.x < 32 && gap_retry_ns && !live.error) transmit_ingress_gap_union();
#endif
    if (!threadIdx.x && !live.error) transmit_repair();
  }
}

extern "C" __global__ void tc_term_funded_api_detached_reply_turn() {
  if (blockIdx.x || blockDim.x != 256 || !reply_endpoint.wire.out_capacity) return;
  __shared__ transport::Frame frames[8];
  const uint64_t before = reply_endpoint.produced;
  transmit_cooperative<8, true>(frames);
  if (!threadIdx.x) {
    ++reply_turns;
    reply_work_turns += reply_endpoint.produced != before;
  }
}

extern "C" __global__ void tc_term_funded_api_detached_reply_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = reply_endpoint.produced;
  out[1] = bridge::load_volatile(reply_endpoint.wire.out_tail);
  out[2] = reply_turns;
  out[3] = reply_work_turns;
  out[4] = reply_credit;
  out[5] = reply_error;
}
} // namespace api_source
