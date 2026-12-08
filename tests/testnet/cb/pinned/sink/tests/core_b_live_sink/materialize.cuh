// Part of core_b_live_sink.cu, included only from there, in order (inside its anonymous namespace).
// Holds: the receipt witnesses' copy (TC_CB_TERM_LIVE_RECEIPTS), the mailbox item helpers and body
// materialization (a range's request bytes and leaves from the ordering module's body).

#if TC_CB_TERM_LIVE_RECEIPTS
namespace rw = term_receipt_wire;
__device__ rw::Outbox* receipts;
__device__ uint32_t witness_sharded;

template<typename G> TC_FN void copy_witnesses(G g) {
  if (!receipts || local.role < rw::WITNESS_ROLE || (local.role > rw::WITNESS_ROLE && !witness_sharded) ||
      tc_cb_exec.stop || !tc_cb_exec.out.result.valid) return;
  const auto& job = tc_cb_exec;
  auto& row = receipts->range[receipts->produced % rw::SEND_SLOTS];
  for (uint32_t i = g.rank(); i < job.in.count; i += g.size()) {
    if (rw::witness_owner(i / rw::PER_FRAME, witness_sharded) != local.role) continue;
    auto& w = row.witness[i];
    w.admission = workload.admissions[i];
    if (w.admission == auth::APPLIED)
      copy32(w.receipt, scratch.leaves[workload.results[i].position - job.parent_executed - 1]);
    else for (auto& byte : w.receipt) byte = 0;
  }
}
#endif

TC_FN bool next_item(const mb::Item& item,uint32_t phase) {
  return !local.error && local.queue && item.sequence==local.consumed+1 && item.phase==phase;
}
TC_FN void fail(mb::Item& item,uint32_t why) {
  local.error=why; __threadfence(); atomicExch(&item.phase,mb::FAILED);
}

TC_FN bool materialize_header(const mb::Body& body, const TermRange& range) {
  const auto* bytes=reinterpret_cast<const uint8_t*>(body.address);
  const uint64_t head=8ull+8ull*body.count;
  return bytes && body.count && body.count<=mb::RECORDS && body.count==range.end-range.begin &&
      body.size>=head && body.size<=batch::WIRE_BODY_CAPACITY &&
      auth::read32(bytes)==batch::BODY_KEPT && auth::read32(bytes+4)==body.count;
}

__device__ uint32_t materialize_mode;
__device__ __constant__ uint32_t BODY_H[8] = {0x5287ec70u, 0xe82b728fu, 0xf4d3a69au, 0x073f6826u, 0x61545c58u, 0xe2af691bu, 0x3ac5157fu, 0x3bb551acu};
__device__ inline void copy_body_words(uint8_t* dst, const uint8_t* source, unsigned size) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(dst);
  if ((addr & 3) == 0) {
    auto* out = reinterpret_cast<uint32_t*>(dst);
    const auto* in = reinterpret_cast<const uint32_t*>(source);
    for (unsigned j = 0; j < size / 4; ++j) out[j] = in[j];
    for (unsigned j = (size / 4) * 4; j < size; ++j) dst[j] = source[j];
  } else if ((addr & 1) == 0) {
    auto* out = reinterpret_cast<uint16_t*>(dst);
    const auto* in = reinterpret_cast<const uint16_t*>(source);
    for (unsigned j = 0; j < size / 2; ++j) out[j] = in[j];
    if (size & 1) dst[size-1] = source[size-1];
  } else {
    for (unsigned j = 0; j < size; ++j) dst[j] = source[j];
  }
}

static __device__ __forceinline__ void materialize_packed_copy(
    uint8_t* target, const uint8_t* source, unsigned length) {
  if (length != 234 || (reinterpret_cast<uintptr_t>(source) & 3) != 2 ||
      (reinterpret_cast<uintptr_t>(target) & 3) != 0) {
    copy_body_words(target, source, length);
    return;
  }
  // The frame follows its four-byte length. The first aligned load uses
  // the last two bytes of that length. The last load ends at byte 233.
  const auto* in = reinterpret_cast<const uint32_t*>(source - 2);
  auto* out = reinterpret_cast<uint32_t*>(target);
  uint32_t prior = in[0];
#pragma unroll 4
  for (uint32_t word = 0; word < 58; ++word) {
    const uint32_t next = in[word + 1];
    out[word] = __funnelshift_r(prior, next, 16);
    prior = next;
  }
  reinterpret_cast<uint16_t*>(target)[116] = uint16_t(prior >> 16);
}

static __device__ __noinline__ void materialize_leaf(const auth::Request& event, uint8_t* out) {
  uint8_t encoded[4];
  const uint8_t prefix[28] = "amoeba/tensor/auth/v1";
  if (materialize_mode < 2 || event.length != 234 || !auth::equal(event.bytes, prefix, sizeof(prefix))) {
    request_leaf(event, encoded, out);
    return;
  }
  Sha256 hash;
  for (unsigned i = 0; i < 8; ++i) hash.h[i] = BODY_H[i];
  const auto* rest = event.bytes + sizeof(prefix);
  if (materialize_mode == 3) {
    sha_block(&hash, rest);
    sha_block(&hash, rest + 64);
    sha_block(&hash, rest + 128);
    uint32_t final[16] = {};
    final[0] = auth::read32(rest + 192);
    final[1] = auth::read32(rest + 196);
    final[2] = auth::read32(rest + 200);
    final[3] = uint32_t(rest[204]) | uint32_t(rest[205]) << 8 | 0x00800000;
    final[15] = 0x70080000;  // SHA message length is 270 bytes.
    sha_block(&hash, reinterpret_cast<const uint8_t*>(final));
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t word = hash.h[i];
      out[4 * i] = uint8_t(word >> 24);
      out[4 * i + 1] = uint8_t(word >> 16);
      out[4 * i + 2] = uint8_t(word >> 8);
      out[4 * i + 3] = uint8_t(word);
    }
    return;
  }
  hash.fill = 0;
  hash.total = 64;
  sha_update(&hash, rest, event.length - sizeof(prefix));
  sha_final(&hash, out);
}

template<bool Seal = true> TC_FN bool materialize_row(const mb::Body& body, uint32_t i) {
  const auto* bytes=reinterpret_cast<const uint8_t*>(body.address);
  const uint64_t head=8ull+8ull*body.count;
  const uint32_t at=auth::read32(bytes+8+4*i), end=i+1<body.count?auth::read32(bytes+12+4*i):body.size;
  if (at<head || end>body.size || at>end || end-at<5) return false;
  const uint32_t n=auth::read32(bytes+at);
  if (n!=end-at-4 || n>auth::MAX_REQUEST_BYTES) return false;
  auto& event=frames[0][i]; event.length=n;
  if (materialize_mode == 3) materialize_packed_copy(event.bytes, bytes + at + 4, n);
  else if (materialize_mode) copy_body_words(event.bytes, bytes + at + 4, n);
  else for (uint32_t byte=0;byte<n;++byte) event.bytes[byte]=bytes[at+4+byte];
  if (!Seal) return true;
  if (!body.group_address()) materialize_leaf(event, leaves[i]);
  else if (i%mb::REPLY_ROWS==0) {
    const uint32_t group=i/mb::REPLY_ROWS;
    const auto* source=reinterpret_cast<const uint8_t*>(body.group_address());
    copy32(leaves[group],source+32*group);
  }
  return true;
}

TC_FN uint32_t body_leaf_count(const mb::Body& body) {
  if (!body.group_address()) return body.count;
  return (body.count+mb::REPLY_ROWS-1)/mb::REPLY_ROWS;
}

__device__ bool materialize(const mb::Body& body, const TermRange& range, uint32_t j, parallel::GridGroup g) {
  if (!materialize_header(body,range)) return false;
  for (uint32_t i=g.rank();i<body.count;i+=g.size())
    if (!materialize_row(body,i)) atomicOr(&local.bad,1u);
  g.sync(); if (local.bad) return false;
  const uint32_t count=body_leaf_count(body);
  for (uint32_t level=1;count>>level;++level) {
    window_level(leaves,nodes,count,level,g.rank(),g.size()); g.sync();
  }
  if (!g.rank()) {
    window_range(leaves,nodes,count,0,count,local.seals[j].root);
    verified_body_groups[j]=body.group_address()!=0;
    local.seals[j].orders=body.count;
  }
  g.sync();
  return true;
}
