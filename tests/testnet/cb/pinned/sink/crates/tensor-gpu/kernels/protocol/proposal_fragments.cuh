// Proposals and journal records in fragments
// (items I7, I10, I11 of the stream runtime plan; decisions D4,
// D5, D8). The rulebook is tests/fragments_model.py; tests/proposal_fragments.cu
// checks this file against it byte for byte.
//
// A node of N requests travels as one proposal HEADER (252 bytes whatever N) and
// F FRAGMENTS of at most FRAGMENT_MAX bytes. Each fragment is checked alone
// against the header: its request bodies hash to a subtree root (RFC 6962, the
// v2 node and empty rules), (index, first, count, body bytes, subroot) to a
// fragment leaf, and its path takes that leaf to the header's request-list root.
// Not the 1,200-byte packet layer (fragments.cuh), which carries each of these
// messages unchanged underneath.
//
// Behind TC_PROPOSAL_FRAGMENTS (off by default) and included by nothing on the
// chain's path yet. Every function that hashes is out of line and keeps no local
// array: integers are staged in the caller's output buffer, larger scratch is
// device memory the caller passes (the CUDA 12.8/12.9 stack-slot hazard).
#pragma once
#if TC_PROPOSAL_FRAGMENTS
#include "auth_wire.cuh"
#include "journal.cuh"

namespace tc::proposal {
constexpr uint32_t MESSAGE_BYTES = 65536, MESSAGE_HEADER = 56;      // genesis.cuh BYTES; messages.cuh message_header
constexpr uint32_t FRAGMENT_MAX = MESSAGE_BYTES - MESSAGE_HEADER;    // 65,480
constexpr uint32_t N_MAX = 16384;                                    // D8: the first safety bound
constexpr uint32_t F_MAX = 256, PATH_HASHES = 8;                        // greedy packing needs <= 228 at N_MAX
constexpr uint32_t REQUEST_MAX = auth::MAX_REQUEST_BYTES, REQUEST_MIN = 1;
constexpr uint32_t FRAGMENT_FIXED = 16 + 32 + 16 + 4;
constexpr uint32_t BODY_CAPACITY = FRAGMENT_MAX - FRAGMENT_FIXED - 32 * PATH_HASHES; // 65,152
constexpr uint32_t HEADER_BYTES = 252;
// The most request records one fragment's bytes can hold (5 bytes each at least).
constexpr uint32_t RECORDS_MAX = (FRAGMENT_MAX - FRAGMENT_FIXED) / (4 + REQUEST_MIN) + 1;
constexpr uint32_t PROPOSAL_HEADER_RECORD = 64, PROPOSAL_FRAGMENT_RECORD = 65; // journal kinds
static_assert(REQUEST_MAX == 883, "the rulebook's REQUEST_MAX");

enum Result : uint32_t { ACCEPTED, COMPLETE, DUPLICATE, UNKNOWN_HEADER, BAD_INDEX, BAD_RANGE, ROOT_MISMATCH,
                         OVERLAP, OVERSIZE, MALFORMED, OVER_BOUND, CONFLICTING_HEADER };

TC_CONST char HEADER_TAG[17] = "TC/proposal-h/v1";
TC_CONST char FRAGMENT_TAG[17] = "TC/proposal-f/v1";
TC_CONST char HEAD_HASH_DOMAIN[32] = "amoeba/tensor/proposal-head/f1";
TC_CONST char BODY_LEAF_DOMAIN[32] = "amoeba/tensor/request-body/f1";
TC_CONST char FRAGMENT_LEAF_DOMAIN[32] = "amoeba/tensor/fragment-leaf/f1";
TC_CONST char MERKLE_NODE_DOMAIN[32] = "amoeba/tensor/merkle-node/v2";
TC_CONST char MERKLE_EMPTY_DOMAIN[32] = "amoeba/tensor/merkle-empty/v2";

struct Header {
  uint32_t market, sunset, count, total, fragments;
  uint64_t view, position, first;
  uint8_t parent[32], events[32], state[32], slots[32], id[32], root[32];
};
// One packed fragment of the leader's node: positions [first, first+count) of the
// node, `bytes` of request records (u32 length + body each).
struct Part { uint32_t first, count, bytes; };
// What a block's check of one delivered fragment found.
struct Check { uint32_t result, slot, index, first, count, bytes, path_count; };
// One node a follower is receiving.
struct Slot {
  Header h; uint8_t hash[32];
  uint32_t live, held_count, positions, body_bytes;
  uint8_t held[F_MAX];
  uint32_t first[F_MAX], count[F_MAX], length[F_MAX];
  const uint8_t* src[F_MAX];  // the held copy's bytes (the delivery buffer, then `store`)
  uint8_t* store;             // F_MAX * FRAGMENT_MAX bytes of device memory
};
template<uint32_t R> struct Receiver { Slot slots[R]; };
// A block's device-memory scratch for checking one fragment.
struct BlockScratch {
  uint32_t offsets[RECORDS_MAX + 1];
  uint8_t leaves[32 * RECORDS_MAX], a[32 * RECORDS_MAX], b[32 * RECORDS_MAX];
  uint8_t subroot[32], leaf[32], walk[32], tmp[32];
};

// ---- Hashes (out of line) ---------------------------------------------------
static __device__ __noinline__ void hash_pair(const uint8_t* l, const uint8_t* r, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, MERKLE_NODE_DOMAIN, 32);
  sha_update(&h, l, 32); sha_update(&h, r, 32); sha_final(&h, out);
}
static __device__ __noinline__ void empty_root(uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, MERKLE_EMPTY_DOMAIN, 32); sha_final(&h, out);
}
// `record` is a u32 length then the body: the leaf hashes it as it stands.
static __device__ __noinline__ void body_leaf(const uint8_t* record, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, BODY_LEAF_DOMAIN, 32);
  sha_update(&h, record, 4 + auth::read32(record)); sha_final(&h, out);
}
// `subroot` must not be `out`.
static __device__ __noinline__ void fragment_leaf(uint32_t index, uint32_t first, uint32_t count, uint32_t bytes,
                                                  const uint8_t* subroot, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, FRAGMENT_LEAF_DOMAIN, 32);
  auth::write32(out, index); auth::write32(out + 4, first); auth::write32(out + 8, count); auth::write32(out + 12, bytes);
  sha_update(&h, out, 16); sha_update(&h, subroot, 32); sha_final(&h, out);
}
static __device__ __noinline__ void header_hash(const uint8_t* bytes, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, HEAD_HASH_DOMAIN, 32); sha_update(&h, bytes, HEADER_BYTES); sha_final(&h, out);
}
TC_FN void copy(uint8_t* out, const uint8_t* in, uint32_t n) { for (uint32_t i = 0; i < n; ++i) out[i] = in[i]; }
TC_FN bool same(const uint8_t* a, const uint8_t* b, uint32_t n) {
  uint8_t d = 0; for (uint32_t i = 0; i < n; ++i) d |= a[i] ^ b[i]; return !d;
}

// ---- The header -------------------------------------------------------------
static __device__ __noinline__ void encode_header(const Header& x, uint8_t* b) {
  copy(b, (const uint8_t*)HEADER_TAG, 16);
  auth::write32(b + 16, x.market); auth::write64(b + 20, x.view); auth::write64(b + 28, x.position);
  copy(b + 36, x.parent, 32); copy(b + 68, x.events, 32); copy(b + 100, x.state, 32);
  auth::write32(b + 132, x.sunset); copy(b + 136, x.slots, 32); copy(b + 168, x.id, 32);
  auth::write64(b + 200, x.first); auth::write32(b + 208, x.count); copy(b + 212, x.root, 32);
  auth::write32(b + 244, x.total); auth::write32(b + 248, x.fragments);
}
static __device__ __noinline__ bool decode_header(const uint8_t* b, uint32_t length, Header& x) {
  if (length != HEADER_BYTES || !same(b, (const uint8_t*)HEADER_TAG, 16)) return false;
  x.market = auth::read32(b + 16); x.view = auth::read64(b + 20); x.position = auth::read64(b + 28);
  copy(x.parent, b + 36, 32); copy(x.events, b + 68, 32); copy(x.state, b + 100, 32);
  x.sunset = auth::read32(b + 132); copy(x.slots, b + 136, 32); copy(x.id, b + 168, 32);
  x.first = auth::read64(b + 200); x.count = auth::read32(b + 208); copy(x.root, b + 212, 32);
  x.total = auth::read32(b + 244); x.fragments = auth::read32(b + 248);
  return true;
}
// The validity rule on a header's counts (I6: a node above N_MAX is refused).
TC_FN bool in_bound(const Header& x) {
  const uint64_t c = x.count, f = x.fragments, t = x.total;
  if (c > N_MAX) return false;
  if (f > F_MAX || f > c) return false;
  if ((c == 0) != (f == 0)) return false;
  if (t > c * (4 + REQUEST_MAX) || t < c * (4 + REQUEST_MIN)) return false;
#if !TC_BATCH_WIRE
  if (f * BODY_CAPACITY < t) return false;
#else
  // S3 (TC_BATCH_WIRE): a reference part names a whole batch's records (up to TC_BATCH_WIRE_BYTES), not
  // one message's worth, so a node's bytes are not bounded by its fragment count. Each records part is
  // still one message (feed checks its bytes against the message it came in).
#endif
  return true;
}
// Path length of leaf `k` in a tree of `size` leaves (bottom-up: a level's odd
// last node is promoted with no sibling).
TC_FN uint32_t path_length(uint32_t k, uint32_t size) {
  uint32_t n = 0;
  for (uint32_t s = size; s > 1; s = (s + 1) >> 1, k >>= 1) n += (k ^ 1u) < s;
  return n;
}

// ---- Trees, block-cooperative ------------------------------------------------
// RFC 6962 root over n leaves, bottom-up (pairs, the odd last node promoted; the
// same tree as the recursive split at the largest power of two). a, b: n*32
// bytes each, neither aliasing `leaves`. Every thread of the block calls it.
static __device__ __noinline__ void block_root(const uint8_t* leaves, uint32_t n, uint8_t* a, uint8_t* b,
                                               uint8_t* out) {
  if (n == 0) { if (!threadIdx.x) empty_root(out); __syncthreads(); return; }
  const uint8_t* src = leaves; uint8_t* dst = a;
  for (uint32_t s = n; s > 1;) {
    const uint32_t next = (s + 1) >> 1;
    for (uint32_t i = threadIdx.x; i < next; i += blockDim.x) {
      if (2 * i + 1 < s) hash_pair(src + 64 * size_t(i), src + 64 * size_t(i) + 32, dst + 32 * size_t(i));
      else copy(dst + 32 * size_t(i), src + 64 * size_t(i), 32);
    }
    __syncthreads();
    src = dst; dst = dst == a ? b : a; s = next;
  }
  if (!threadIdx.x) copy(out, src, 32);
  __syncthreads();
}

// ---- Leader: build -----------------------------------------------------------
// The node's requests are an arena of records (u32 length + body), record i at
// offsets[i], offsets[n] the arena's end: the bytes fragments carry as they stand.
// Greedy packing in arrival order against the fixed BODY_CAPACITY. One thread.
static __device__ __noinline__ uint32_t pack(const uint32_t* offsets, uint32_t n, Part* parts) {
  uint32_t f = 0, first = 0, used = 0, count = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t w = offsets[i + 1] - offsets[i];
    if (count && used + w > BODY_CAPACITY) { parts[f++] = {first, count, used}; first = i; used = count = 0; }
    used += w; ++count;
  }
  if (count) parts[f++] = {first, count, used};
  return f;
}
// The fragment-leaf tree, all levels kept (level 0 at `levels`, F leaves; each
// next level follows the last), and the root. One block; `subroots` per part.
static __device__ __noinline__ void block_part_tree(const Part* parts, uint32_t f, const uint8_t* subroots,
                                                    uint8_t* levels, uint8_t* root) {
  for (uint32_t k = threadIdx.x; k < f; k += blockDim.x)
    fragment_leaf(k, parts[k].first, parts[k].count, parts[k].bytes, subroots + 32 * k, levels + 32 * k);
  __syncthreads();
  if (f == 0) { if (!threadIdx.x) empty_root(root); __syncthreads(); return; }
  uint32_t off = 0;
  for (uint32_t s = f; s > 1;) {
    const uint32_t next = (s + 1) >> 1;
    for (uint32_t i = threadIdx.x; i < next; i += blockDim.x) {
      uint8_t* d = levels + 32 * (off + s + i);
      if (2 * i + 1 < s) hash_pair(levels + 32 * (off + 2 * i), levels + 32 * (off + 2 * i + 1), d);
      else copy(d, levels + 32 * (off + 2 * i), 32);
    }
    __syncthreads();
    off += s; s = next;
  }
  if (!threadIdx.x) copy(root, levels + 32 * off, 32);
  __syncthreads();
}
// Fragment k's path, bottom first. Returns its length.
TC_FN uint32_t part_path(const uint8_t* levels, uint32_t f, uint32_t k, uint8_t* path) {
  uint32_t n = 0, off = 0;
  for (uint32_t s = f; s > 1; off += s, s = (s + 1) >> 1, k >>= 1)
    if ((k ^ 1u) < s) copy(path + 32 * n++, levels + 32 * (off + (k ^ 1u)), 32);
  return n;
}
// Encode fragment k into `out` (FRAGMENT_MAX bytes); all threads of a block.
// Returns its length to every thread.
static __device__ __noinline__ uint32_t block_encode_fragment(const uint8_t* hh, uint32_t k, const Part& p,
                                                               const uint8_t* levels, uint32_t f,
                                                               const uint8_t* arena, const uint32_t* offsets,
                                                               uint8_t* out) {
  const uint32_t plen = path_length(k, f), body = FRAGMENT_FIXED + 32 * plen;
  if (!threadIdx.x) {
    copy(out, (const uint8_t*)FRAGMENT_TAG, 16); copy(out + 16, hh, 32);
    auth::write32(out + 48, k); auth::write32(out + 52, p.first); auth::write32(out + 56, p.count);
    auth::write32(out + 60, p.bytes); auth::write32(out + 64, plen);
    part_path(levels, f, k, out + FRAGMENT_FIXED);
  }
  const uint8_t* src = arena + offsets[p.first];
  for (uint32_t i = threadIdx.x; i < p.bytes; i += blockDim.x) out[body + i] = src[i];
  __syncthreads();
  return body + p.bytes;
}

// ---- Follower: headers ---------------------------------------------------------
template<uint32_t R>
TC_FN void receiver_init(Receiver<R>& r, uint8_t* store, size_t stride) {
  for (uint32_t s = 0; s < R; ++s) { r.slots[s].live = 0; r.slots[s].store = store + stride * s; }
}
// One thread. The slot used is returned in `slot` (ACCEPTED, COMPLETE, DUPLICATE).
// `x` and `hash_scratch` are device-memory scratch.
template<uint32_t R>
static __device__ __noinline__ uint32_t accept_header(Receiver<R>& r, const uint8_t* raw, uint32_t length,
                                                      Header& x, uint8_t* hash_scratch, uint32_t& slot) {
  slot = R;
  if (length > FRAGMENT_MAX) return OVERSIZE;
  if (!decode_header(raw, length, x)) return MALFORMED;
  if (!in_bound(x)) return OVER_BOUND;
  header_hash(raw, hash_scratch);
  for (uint32_t s = 0; s < R; ++s) {
    const Slot& o = r.slots[s];
    if (o.live && same(o.h.id, x.id, 32)) {
      if (!same(o.hash, hash_scratch, 32)) return CONFLICTING_HEADER;
      slot = s; return DUPLICATE;
    }
  }
  for (uint32_t s = 0; s < R; ++s) if (!r.slots[s].live) {
    Slot& o = r.slots[s];
    o.h = x; copy(o.hash, hash_scratch, 32);
    o.held_count = o.positions = o.body_bytes = 0;
    for (uint32_t k = 0; k < F_MAX; ++k) o.held[k] = 0;
    o.live = 1; slot = s;
    return x.count ? ACCEPTED : COMPLETE;
  }
  return OVER_BOUND; // no free slot: the runtime sizes R; the fixture never fills it
}
TC_FN bool complete(const Slot& o) {
  return o.held_count == o.h.fragments && o.positions == o.h.count && o.body_bytes == o.h.total;
}
// Positions [0, n) of the node a follower may execute now: fragments 0..k all
// held, each starting where the one before ended (D4; tentative until the vote).
TC_FN uint32_t executable_prefix(const Slot& o) {
  uint32_t n = 0;
  for (uint32_t k = 0; k < o.h.fragments; ++k) {
    if (!o.held[k] || o.first[k] != n) break;
    n += o.count[k];
  }
  return n;
}

// ---- Follower: one fragment alone against its header (block) -------------------
// All threads of a block. c.result as tests/fragments_model.py Receiver.accept_fragment
// up to (not including) the held-set rules, which `admit` applies in delivery order.
template<uint32_t R>
static __device__ __noinline__ void block_check(const Receiver<R>& r, const uint8_t* raw, uint32_t length,
                                                Check& c, BlockScratch& s) {
  __shared__ uint32_t decided, records;
  if (!threadIdx.x) {
    decided = 1; c.slot = R; c.result = MALFORMED;
    if (length > FRAGMENT_MAX) c.result = OVERSIZE;
    else if (length < 48 || !same(raw, (const uint8_t*)FRAGMENT_TAG, 16)) c.result = MALFORMED;
    else {
      c.result = UNKNOWN_HEADER;
      for (uint32_t i = 0; i < R; ++i)
        if (r.slots[i].live && same(r.slots[i].hash, raw + 16, 32)) { c.slot = i; c.result = MALFORMED; }
    }
    if (c.slot < R && length >= FRAGMENT_FIXED) {
      const Header& h = r.slots[c.slot].h;
      c.index = auth::read32(raw + 48); c.first = auth::read32(raw + 52); c.count = auth::read32(raw + 56);
      c.bytes = auth::read32(raw + 60); c.path_count = auth::read32(raw + 64);
      bool ok = c.path_count <= PATH_HASHES && length >= FRAGMENT_FIXED + 32 * c.path_count;
      uint32_t o = FRAGMENT_FIXED + 32 * c.path_count, n = 0;
      if (ok && length - o != c.bytes) ok = false;
      while (ok && o < length) {
        if (length - o < 4) { ok = false; break; }
        const uint32_t m = auth::read32(raw + o);
        if (m < REQUEST_MIN || m > REQUEST_MAX || length - o - 4 < m) { ok = false; break; }
        s.offsets[n++] = o; o += 4 + m;
      }
      if (ok && n != c.count) ok = false;
      if (!ok) c.result = MALFORMED;
      else if (c.index >= h.fragments) c.result = BAD_INDEX;
      else if (!c.count || uint64_t(c.first) + c.count > h.count) c.result = BAD_RANGE;
      else if (c.path_count != path_length(c.index, h.fragments)) c.result = ROOT_MISMATCH;
      else { decided = 0; records = n; }
    }
  }
  __syncthreads();
  if (decided) return;
  for (uint32_t i = threadIdx.x; i < records; i += blockDim.x) body_leaf(raw + s.offsets[i], s.leaves + 32 * i);
  __syncthreads();
  block_root(s.leaves, records, s.a, s.b, s.subroot);
  if (!threadIdx.x) {
    const Header& h = r.slots[c.slot].h;
    fragment_leaf(c.index, c.first, c.count, c.bytes, s.subroot, s.walk);
    const uint8_t* path = raw + FRAGMENT_FIXED;
    uint32_t k = c.index, j = 0;
    for (uint32_t sz = h.fragments; sz > 1; sz = (sz + 1) >> 1, k >>= 1) {
      if (k & 1) { hash_pair(path + 32 * j++, s.walk, s.tmp); copy(s.walk, s.tmp, 32); }
      else if (k + 1 < sz) { hash_pair(s.walk, path + 32 * j++, s.tmp); copy(s.walk, s.tmp, 32); }
    }
    c.result = same(s.walk, h.root, 32) ? ACCEPTED : ROOT_MISMATCH;
  }
  __syncthreads();
}
// The held-set rules, one thread, in delivery order: duplicate, overlap, complete.
template<uint32_t R>
static __device__ __noinline__ uint32_t admit(Receiver<R>& r, const uint8_t* raw, uint32_t length, const Check& c) {
  if (c.result != ACCEPTED) return c.result;
  Slot& o = r.slots[c.slot];
  const uint32_t k = c.index;
  if (o.held[k]) return o.length[k] == length && same(o.src[k], raw, length) ? DUPLICATE : ROOT_MISMATCH;
  const uint64_t a0 = c.first, a1 = uint64_t(c.first) + c.count;
  for (uint32_t j = 0; j < o.h.fragments; ++j)
    if (o.held[j] && a0 < uint64_t(o.first[j]) + o.count[j] && o.first[j] < a1) return OVERLAP;
  o.held[k] = 1; o.first[k] = c.first; o.count[k] = c.count; o.length[k] = length; o.src[k] = raw;
  ++o.held_count; o.positions += c.count; o.body_bytes += c.bytes;
  return complete(o) ? COMPLETE : ACCEPTED;
}
// Move a held fragment from the delivery buffer into the slot's store (block).
static __device__ __noinline__ void block_store(Slot& o, uint32_t k) {
  uint8_t* d = o.store + size_t(FRAGMENT_MAX) * k;
  const uint8_t* src = o.src[k];
  if (src == d) return;
  for (uint32_t i = threadIdx.x; i < o.length[k]; i += blockDim.x) d[i] = src[i];
  __syncthreads();
  if (!threadIdx.x) o.src[k] = d;
  __syncthreads();
}
// The node's request records in order, from a complete slot (block per fragment;
// `at` = the byte offset of fragment k's records in `out`, from the held counts).
static __device__ __noinline__ void block_reassemble(const Slot& o, uint32_t k, uint32_t at, uint8_t* out) {
  const uint32_t body = FRAGMENT_FIXED + 32 * auth::read32(o.src[k] + 64);
  const uint32_t n = o.length[k] - body;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) out[at + i] = o.src[k][body + i];
  __syncthreads();
}

// ---- Journal: header and fragments as records of their exact bytes -------------
// Stage one record, acknowledge it as the storage helper would after its fsync,
// and append the framed record to `log`. One thread; `ack` is device memory.
template<uint32_t P>
static __device__ __noinline__ bool journal_append(journal::Fence<P>& f, uint32_t kind, const uint8_t* payload,
                                                   uint32_t length, uint8_t* log, uint64_t& used, journal::Ack& ack) {
  if (!journal::stage(f, kind, payload, length)) return false;
  for (uint32_t i = 0; i < f.length; ++i) log[used + i] = f.bytes[i];
  used += f.length;
  ack.sequence = f.expected.sequence;
  for (uint32_t i = 0; i < 32; ++i) ack.hash[i] = f.expected.hash[i];
  return journal::acknowledge(f, ack);
}
} // namespace tc::proposal
#endif
