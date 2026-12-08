#pragma once
// S5b sub-slice B:
// the runtime's proposals and node records in fragments
// (proposal_fragments.cuh's formats and hashes).
//
// A command that carries a node's requests (STORE_PREFIX, LEADER_PROPOSAL,
// CATCH_UP_NODE, CERTIFIED_HISTORY) travels, and is journaled, as
//   HEAD:     u32 64 | the command as encode_command writes it without the
//             request records (its `count` stays) | the 252-byte proposal header
//   FRAGMENT: u32 65 | the fragment exactly as proposal_fragments.cuh lays it out
//             (tag, header hash, index, first, count, bytes, path, records).
// The same bytes are a COMMAND_MESSAGE's payload and a journal record's payload
// (record kinds 64 and 65), so the journal holds the exact wire bytes; replay,
// recovery, catch-up and the client's archive read them through the same
// `feed`. A fragment is checked alone against the header it names (its records
// hash to its subroot, its leaf and path reach the header's request root)
// before any of its records is read into the command; the command is handed on
// only when every fragment is held (`complete`), so a vote follows the whole
// node. Packing is greedy in arrival order against RT_CAPACITY (smaller than the
// module's BODY_CAPACITY: a fragment's journal record must still be one
// JOURNAL_RECORD message, serve_journal's payload + 104 <= 65,536 bytes).
//
// Single-thread code (the actor's command path is one thread). Every hashing
// helper is out of line and keeps no local array (the CUDA 12.x stack-slot
// hazard): scratch is the caller's device memory (FragScratch).
#if TC_PROPOSAL_FRAGMENTS
#include "proposal_fragments.cuh"

namespace tc::consensus {
constexpr uint32_t FRAG_HEAD_KIND = proposal::PROPOSAL_HEADER_RECORD;   // 64
constexpr uint32_t FRAG_PART_KIND = proposal::PROPOSAL_FRAGMENT_RECORD; // 65
#ifndef TC_FRAG_CAPACITY
#define TC_FRAG_CAPACITY 65024
#endif
// A test build may pack smaller fragments (-DTC_FRAG_CAPACITY=8192: several
// fragments a node at H = 256 under the load), the same code otherwise.
constexpr uint32_t RT_CAPACITY = TC_FRAG_CAPACITY;
static_assert(RT_CAPACITY >= 4 + auth::MAX_REQUEST_BYTES, "a fragment holds the largest record");
constexpr uint32_t RT_RECORD_MAX = 4 + auth::MAX_REQUEST_BYTES;          // 887
constexpr uint32_t RT_PER_FRAGMENT = RT_CAPACITY / RT_RECORD_MAX;        // 73 records of the largest size
static_assert(RT_CAPACITY <= proposal::BODY_CAPACITY, "the runtime packs within the module's capacity");
static_assert(4 + proposal::FRAGMENT_FIXED + 32 * proposal::PATH_HASHES + RT_CAPACITY + 104 <= proposal::MESSAGE_BYTES,
              "a fragment's journal record is one JOURNAL_RECORD message");
// The most fragments a node of H requests packs into (each holds at least
// RT_PER_FRAGMENT records), and the journal records one staged node takes.
template<uint32_t H> __host__ __device__ constexpr uint32_t frags_for() { return (H + RT_PER_FRAGMENT - 1) / RT_PER_FRAGMENT; }
TC_FN bool fragment_kind(uint32_t kind) {
  return kind == STORE_PREFIX || kind == LEADER_PROPOSAL || kind == CATCH_UP_NODE || kind == CERTIFIED_HISTORY;
}
enum FeedResult : uint32_t { FEED_NONE, FEED_HELD, FEED_COMPLETE, FEED_REFUSED };

template<uint32_t H> struct alignas(16) FragScratch {
  static constexpr uint32_t F = frags_for<H>();
  uint32_t f, pad[3];
  uint32_t first[F], count[F], bytes[F];
  uint8_t leaves[32 * H], a[32 * H], b[32 * H];
  uint8_t levels[32 * 2 * F + 32];
  uint8_t subroot[32], walk[32], tmp[32], len4[16];
  uint8_t header[proposal::HEADER_BYTES + 4], hash[32];
  proposal::Header h;
};
#if TC_FRAG_GRID
// TC_FRAG_GRID (off): a received FRAGMENT's record leaves and its
// subroot made on the grid's lanes (the check job, queued from the receive path as the signature precheck is; the
// subroot by the window-tree builder, receipts.cuh window_level / window_range: the same RFC 6962 tree and node
// hash as seq_root, so the same bytes). `feed` takes them only for exactly the bytes it reads (same place, same
// length) and still runs every check it ran: the framing, the count, the fragment leaf, the path to the header's
// root, the overlap. What it refuses, and when, is unchanged; only who hashes. One record a runtime.
#if !(defined(TC_LANE_WINDOW_TREE) && TC_LANE_WINDOW_TREE)
#error "TC_FRAG_GRID builds the subroot with the window-tree builder (TC_LANE_WINDOW_TREE)"
#endif
#ifndef TC_FRAG_GRID_MAX
#define TC_FRAG_GRID_MAX 4096
#endif
#ifndef TC_FRAG_GRID_MIN
#define TC_FRAG_GRID_MIN 8  // fewer records: hashed in the turn as before (a job's barriers cost more)
#endif
struct FragPre {
  const uint8_t* payload; uint32_t length, count, ready, pad;
  uint32_t offsets[TC_FRAG_GRID_MAX];       // record i at payload + 4 + offsets[i]
  uint8_t subroot[32];
  uint8_t leaves[TC_FRAG_GRID_MAX][32], nodes[TC_FRAG_GRID_MAX][32];
};
__device__ FragPre tc_frag_pre;
__device__ unsigned long long tc_frag_pre_counts[4];  // queued, taken by feed, fed with no match (hashed in the turn), records
// A FRAGMENT payload's records found as feed finds them (its framing rules); false: not worth a job, or feed refuses it.
TC_FN bool frag_pre_parse(FragPre& w, const uint8_t* payload, uint32_t len) {
  if (len < 4 || auth::read32(payload) != FRAG_PART_KIND) return false;
  const uint8_t* p = payload + 4; const uint32_t l = len - 4;
  if (l > proposal::FRAGMENT_MAX || l < proposal::FRAGMENT_FIXED) return false;
  const uint32_t count = auth::read32(p + 56), plen = auth::read32(p + 64);
  if (plen > proposal::PATH_HASHES || l < proposal::FRAGMENT_FIXED + 32 * plen) return false;
  if (count < TC_FRAG_GRID_MIN || count > TC_FRAG_GRID_MAX) return false;
  uint32_t o = proposal::FRAGMENT_FIXED + 32 * plen, n = 0;
  while (o < l) {
    if (l - o < 4 || n >= count) return false;
    const uint32_t m = auth::read32(p + o);
    if (m < proposal::REQUEST_MIN || m > proposal::REQUEST_MAX || l - o - 4 < m) return false;
    w.offsets[n++] = o; o += 4 + m;
  }
  if (n != count) return false;
  w.payload = payload; w.length = len; w.count = n; w.ready = 0;
  return true;
}
#endif
// One node being received from one source.
template<uint32_t N, uint32_t H> struct alignas(16) CommandAssembly {
  static constexpr uint32_t F = frags_for<H>();
  Command<N,H> cmd;
  proposal::Header h;
  uint8_t hash[32];
  uint32_t live, held_count, positions, body_bytes;
  // done: the last node completed here; last: the fragment that completed it
  // (fed again, e.g. a replayed record retried after GPU_PENDING, it completes again).
  uint32_t done, last, unknown, pad;  // unknown: refusals of a fragment naming no live header (stale copies)
  uint32_t first[F], count[F];
  uint8_t held[(F + 15) / 16 * 16];
};

// H(BODY_LEAF_DOMAIN || u32 length || body): body_leaf over the record as it travels.
static __device__ __noinline__ void request_leaf(const auth::Request& q, uint8_t* len4, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, (const uint8_t*)proposal::BODY_LEAF_DOMAIN, 32);
  auth::write32(len4, q.length); sha_update(&h, len4, 4); sha_update(&h, q.bytes, q.length); sha_final(&h, out);
}
// RFC 6962 root, bottom-up, one thread (proposal::block_root's tree).
static __device__ __noinline__ void seq_root(const uint8_t* leaves, uint32_t n, uint8_t* a, uint8_t* b, uint8_t* out) {
  if (!n) { proposal::empty_root(out); return; }
  const uint8_t* src = leaves; uint8_t* dst = a;
  for (uint32_t s = n; s > 1;) {
    const uint32_t next = (s + 1) >> 1;
    for (uint32_t i = 0; i < next; ++i) {
      if (2 * i + 1 < s) proposal::hash_pair(src + 64 * size_t(i), src + 64 * size_t(i) + 32, dst + 32 * size_t(i));
      else proposal::copy(dst + 32 * size_t(i), src + 64 * size_t(i), 32);
    }
    src = dst; dst = dst == a ? b : a; s = next;
  }
  proposal::copy(out, src, 32);
}

// The leader's (and any re-encoder's) plan of a node: packing, subroots, the
// fragment-leaf tree, the header and its hash. False when it cannot be packed.
template<uint32_t N, uint32_t H>
static __device__ __noinline__ bool frag_plan(const Command<N,H>& c, FragScratch<H>& s) {
  constexpr uint32_t F = FragScratch<H>::F;
  if (c.count > H) return false;
  uint32_t f = 0, first = 0, used = 0, n = 0, total = 0;
  for (uint32_t i = 0; i < c.count; ++i) {
    const uint32_t len = c.events[i].length;
    if (len < proposal::REQUEST_MIN || len > proposal::REQUEST_MAX) return false;
#if TC_STREAM_RING && TC_S5C_LEAF_RING
    // S5c: the leaf kept with the event, when the ring holds it; else made and kept.
    if (const uint8_t* kept = leaf_get(c.events, i)) {
      proposal::copy(s.leaves + 32 * size_t(i), kept, 32); ++c.events.ring->leaf_hits;
#ifdef TC_BREAK_S5C_LEAF_RING
      s.leaves[32 * size_t(i)] ^= 1; // broken build: a kept leaf read wrong
#endif
    } else {
      request_leaf(c.events[i], s.len4, s.leaves + 32 * size_t(i)); leaf_put(c.events, i, s.leaves + 32 * size_t(i));
      if (c.events.ring) ++c.events.ring->leaf_misses;
    }
#else
    request_leaf(c.events[i], s.len4, s.leaves + 32 * size_t(i));
#endif
    const uint32_t w = 4 + len; total += w;
    if (n && used + w > RT_CAPACITY) {
      if (f == F) return false;
      s.first[f] = first; s.count[f] = n; s.bytes[f] = used; ++f; first = i; used = n = 0;
    }
    used += w; ++n;
  }
  if (n) { if (f == F) return false; s.first[f] = first; s.count[f] = n; s.bytes[f] = used; ++f; }
  s.f = f;
  for (uint32_t k = 0; k < f; ++k) {
    seq_root(s.leaves + 32 * size_t(s.first[k]), s.count[k], s.a, s.b, s.subroot);
    proposal::fragment_leaf(k, s.first[k], s.count[k], s.bytes[k], s.subroot, s.levels + 32 * k);
  }
  auto& h = s.h;
  if (!f) proposal::empty_root(h.root);
  else {
    uint32_t off = 0;
    for (uint32_t sz = f; sz > 1;) {
      const uint32_t next = (sz + 1) >> 1;
      for (uint32_t i = 0; i < next; ++i) {
        uint8_t* d = s.levels + 32 * (off + sz + i);
        if (2 * i + 1 < sz) proposal::hash_pair(s.levels + 32 * (off + 2 * i), s.levels + 32 * (off + 2 * i + 1), d);
        else proposal::copy(d, s.levels + 32 * (off + 2 * i), 32);
      }
      off += sz; sz = next;
    }
    proposal::copy(h.root, s.levels + 32 * off, 32);
  }
  const Node& x = c.node;
  h.market = x.market; h.sunset = x.sunset; h.count = c.count; h.total = total; h.fragments = f;
  h.view = x.view; h.position = x.position; h.first = x.position + 1 - c.count;
  proposal::copy(h.parent, x.parent, 32); proposal::copy(h.events, x.history, 32); proposal::copy(h.state, x.state, 32);
  proposal::copy(h.id, x.id, 32);
#if TC_MAKER_SLOTS
  proposal::copy(h.slots, x.slots, 32);
#else
  for (auto& b : h.slots) b = 0;
#endif
  proposal::encode_header(h, s.header); proposal::header_hash(s.header, s.hash);
  return true;
}
// Payloads (what follows a message header; a journal record's payload).
template<uint32_t N, uint32_t H>
TC_FN void encode_head(wire::Writer& w, const Command<N,H>& c, const FragScratch<H>& s) {
  w.u32(FRAG_HEAD_KIND); encode_command(w, c, false); w.bytes(s.header, proposal::HEADER_BYTES);
}
template<uint32_t N, uint32_t H>
static __device__ __noinline__ void encode_part(wire::Writer& w, const Command<N,H>& c, const FragScratch<H>& s, uint32_t k) {
  if (k >= s.f) { w.ok = false; return; }
  w.u32(FRAG_PART_KIND); w.bytes((const uint8_t*)proposal::FRAGMENT_TAG, 16); w.bytes(s.hash, 32);
  w.u32(k); w.u32(s.first[k]); w.u32(s.count[k]); w.u32(s.bytes[k]);
  w.u32(proposal::path_length(k, s.f));
  uint32_t off = 0, j = k;
  for (uint32_t sz = s.f; sz > 1; off += sz, sz = (sz + 1) >> 1, j >>= 1)
    if ((j ^ 1u) < sz) w.bytes(s.levels + 32 * (off + (j ^ 1u)), 32);
  for (uint32_t i = s.first[k]; i < s.first[k] + s.count[k]; ++i) wire::encode(w, c.events[i]);
}

// The header form's 252 bytes are its payload's last bytes.
template<uint32_t N, uint32_t H>
TC_FN bool head_consistent(const Command<N,H>& c, const proposal::Header& h) {
  const Node& x = c.node;
  bool ok = h.count == c.count && c.count <= H && proposal::in_bound(h) && h.fragments <= frags_for<H>() &&
            h.market == x.market && h.sunset == x.sunset && h.view == x.view && h.position == x.position &&
            h.first == x.position + 1 - c.count &&
            proposal::same(h.parent, x.parent, 32) && proposal::same(h.events, x.history, 32) &&
            proposal::same(h.state, x.state, 32) && proposal::same(h.id, x.id, 32);
#if TC_MAKER_SLOTS
  ok = ok && proposal::same(h.slots, x.slots, 32);
#endif
  return ok;
}
// A HEAD or FRAGMENT payload into `s`. FEED_NONE: not one of them (decode it
// as before). FEED_HELD: taken in, nothing to act on yet. FEED_COMPLETE:
// `s.cmd` is the whole command. FEED_REFUSED: dropped (counted by the caller).
template<uint32_t N, uint32_t H>
static __device__ __noinline__ uint32_t feed(CommandAssembly<N,H>& s, const uint8_t* p, uint32_t len, FragScratch<H>& x) {
  if (len < 4) return FEED_NONE;
  const uint32_t kind = auth::read32(p);
  if (kind == FRAG_HEAD_KIND) {
    if (len < 8 + proposal::HEADER_BYTES) return FEED_REFUSED;
    const uint8_t* raw = p + len - proposal::HEADER_BYTES;
    if (!proposal::decode_header(raw, proposal::HEADER_BYTES, x.h)) return FEED_REFUSED;
    proposal::header_hash(raw, x.hash);
    // A copy of the header being assembled: what is held stays.
    if (s.live && proposal::same(s.hash, x.hash, 32)) return FEED_HELD;
    wire::Reader r{p + 4, len - 4 - proposal::HEADER_BYTES, 0, true}; decode_command(r, s.cmd, false);
    if (!r.end() || !fragment_kind(s.cmd.kind) || !head_consistent(s.cmd, x.h)) { s.live = 0; return FEED_REFUSED; }
    s.h = x.h; proposal::copy(s.hash, x.hash, 32); s.done = 0; s.last = UINT32_MAX;
    s.held_count = s.positions = s.body_bytes = 0;
    for (auto& b : s.held) b = 0;
#if defined(TC_BREAK_FRAG_VOTE_MISSING)
    // Broken build (B): a node handed on (staged, voted) with its last fragment missing.
    if (s.h.fragments <= 1) { s.live = 0; return FEED_COMPLETE; }
#endif
    if (!s.cmd.count) { s.live = 0; s.done = 1; return FEED_COMPLETE; }
    s.live = 1; return FEED_HELD;
  }
  if (kind != FRAG_PART_KIND) return FEED_NONE;
#if TC_FRAG_GRID
  // The lanes' leaves and subroot, when they are of exactly these bytes (frag_pre_parse found the same records).
  const bool pre = tc_frag_pre.ready && tc_frag_pre.payload == p && tc_frag_pre.length == len;
#endif
  p += 4; len -= 4;
  if (len > proposal::FRAGMENT_MAX || len < proposal::FRAGMENT_FIXED ||
      !proposal::same(p, (const uint8_t*)proposal::FRAGMENT_TAG, 16)) return FEED_REFUSED;
  const uint32_t index = auth::read32(p + 48);
  if (!proposal::same(p + 16, s.hash, 32)) { ++s.unknown; return FEED_REFUSED; } // UNKNOWN_HEADER
  if (!s.live) { if (s.done && index == s.last) return FEED_COMPLETE; ++s.unknown; return FEED_REFUSED; }
  const auto& h = s.h;
  const uint32_t first = auth::read32(p + 52), count = auth::read32(p + 56),
                 bytes = auth::read32(p + 60), plen = auth::read32(p + 64);
  if (plen > proposal::PATH_HASHES || len < proposal::FRAGMENT_FIXED + 32 * plen) return FEED_REFUSED;
  const uint32_t body = proposal::FRAGMENT_FIXED + 32 * plen;
  if (len - body != bytes || index >= h.fragments || !count || uint64_t(first) + count > h.count ||
      plen != proposal::path_length(index, h.fragments)) return FEED_REFUSED;
  // The records: framing, then their leaves.
  uint32_t o = body, n = 0;
  while (o < len) {
    if (len - o < 4 || n >= H) return FEED_REFUSED;
    const uint32_t m = auth::read32(p + o);
    if (m < proposal::REQUEST_MIN || m > proposal::REQUEST_MAX || len - o - 4 < m) return FEED_REFUSED;
#if TC_FRAG_GRID
    if (!pre)
#endif
    proposal::body_leaf(p + o, x.leaves + 32 * size_t(n));
    ++n; o += 4 + m;
  }
  if (n != count) return FEED_REFUSED;
#if TC_FRAG_GRID
  if (pre && tc_frag_pre.count == n) {
    for (uint32_t i = 0; i < n; ++i) proposal::copy(x.leaves + 32 * size_t(i), tc_frag_pre.leaves[i], 32);
    proposal::copy(x.subroot, tc_frag_pre.subroot, 32); atomicAdd(&tc_frag_pre_counts[1], 1ull); atomicAdd(&tc_frag_pre_counts[3], n);
  } else {
    if (pre) { for (uint32_t i = 0, q = body; i < n; ++i) { proposal::body_leaf(p + q, x.leaves + 32 * size_t(i)); q += 4 + auth::read32(p + q); } }
    if (pre) atomicAdd(&tc_frag_pre_counts[2], 1ull);
    seq_root(x.leaves, n, x.a, x.b, x.subroot);
  }
#else
  seq_root(x.leaves, n, x.a, x.b, x.subroot);
#endif
  proposal::fragment_leaf(index, first, count, bytes, x.subroot, x.walk);
  {
    const uint8_t* path = p + proposal::FRAGMENT_FIXED; uint32_t k = index, j = 0;
    for (uint32_t sz = h.fragments; sz > 1; sz = (sz + 1) >> 1, k >>= 1) {
      if (k & 1) { proposal::hash_pair(path + 32 * j++, x.walk, x.tmp); proposal::copy(x.walk, x.tmp, 32); }
      else if (k + 1 < sz) { proposal::hash_pair(x.walk, path + 32 * j++, x.tmp); proposal::copy(x.walk, x.tmp, 32); }
    }
  }
  if (!proposal::same(x.walk, h.root, 32)) return FEED_REFUSED;               // ROOT_MISMATCH
  if (s.held[index]) return FEED_HELD;                                         // DUPLICATE
  const uint64_t a0 = first, a1 = uint64_t(first) + count;
  for (uint32_t j = 0; j < h.fragments; ++j)
    if (s.held[j] && a0 < uint64_t(s.first[j]) + s.count[j] && s.first[j] < a1) return FEED_REFUSED; // OVERLAP
  // Verified: its records into the command.
  wire::Reader r{p + body, bytes, 0, true};
  for (uint32_t i = 0; i < count; ++i) wire::decode(r, s.cmd.events[first + i]);
  if (!r.end()) return FEED_REFUSED;
#if TC_STREAM_RING && TC_S5C_LEAF_RING
  // S5c: this fragment's record leaves (checked against its root above) kept with its events.
  for (uint32_t i = 0; i < count; ++i) leaf_put(s.cmd.events, first + i, x.leaves + 32 * size_t(i));
#endif
  s.held[index] = 1; s.first[index] = first; s.count[index] = count;
  ++s.held_count; s.positions += count; s.body_bytes += bytes;
#if defined(TC_BREAK_FRAG_VOTE_MISSING)
  if (s.held_count + 1 == h.fragments) { s.live = 0; s.done = 1; s.last = index; return FEED_COMPLETE; }
#endif
  if (s.held_count == h.fragments && s.positions == h.count && s.body_bytes == h.total) {
    s.live = 0; s.done = 1; s.last = index; return FEED_COMPLETE;
  }
  return FEED_HELD;
}
// A whole command's fields into `out` (the request records up to its count only).
template<uint32_t N, uint32_t H>
static __device__ __noinline__ void copy_command(Command<N,H>& out, const Command<N,H>& in) {
  out.kind = in.kind; out.count = in.count; out.node = in.node;
#if TC_STREAM_RING
  events_share(out.events, in.events); // shared: written once
#else
  for (uint32_t i = 0; i < in.count && i < H; ++i) out.events[i] = in.events[i];
#endif
  using C = Command<N,H>;
  const size_t from = offsetof(C, proposal);
  static_assert(offsetof(C, proposal) % 4 == 0 && sizeof(C) % 4 == 0, "4-byte copy");
  const uint32_t* s = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(&in) + from);
  uint32_t* d = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(&out) + from);
  for (size_t i = 0; i < (sizeof(Command<N,H>) - from) / 4; ++i) d[i] = s[i];
}
} // namespace tc::consensus
#endif
