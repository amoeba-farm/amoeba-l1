// Catch-up from the leader's body archive. Included in funded (the funded stream
// fixture) before the mixed extent repair, which calls want().
//
// A follower that fell further behind than the leader's source ring (TC_TERM_API_SOURCE_SLOTS ranges) used to be
// stranded for good: its WANT named a range whose source slot a newer range had taken, source_holds() was false and
// the WANT was dropped without a trace, again and again. Now the leader's card names that range to its host in a
// mapped mailbox; the host only moves bytes: it copies the body the leader archived (its own verified bytes, the
// background archive's queued copy or file) into a replay slot in card memory with the copy engine and writes the
// answer word. The card checks the size against its own record of the range and sends the body from that slot as
// ordinary body fragments (TC/batch/v1, the range's body id), only to that follower; the follower takes them as
// any body and verifies the root its proposal names, as always. The leader also sends the next ranges after the
// one asked (SLOTS in all), so a follower that lost a whole stretch gets it back in one stream; it slides with the
// follower's own WANTs, and stops where the source ring holds the range again (the ordinary bulk path from there).
//
// With the range ring (production) the leader retires a range's own state (proposal, size, body id) as soon as it is
// committed, sent and executed, whatever the followers hold. So the leader also keeps a small header for each range
// it retires (`headers`, HEADERS of them, by range: written once by the ring's owner at retirement, read by index):
// the body's id and size, which a WANT for that range is matched against, and the proposal's anchor, range and
// signature, which recovery re-sends to a follower whose STATUS lacks it (the certificates are already kept by end,
// recovery's CERT_RING). Nothing is signed again: every byte re-sent is one the leader signed and sent once.
//
// Nothing here runs unless the host configured it (tc_term_archive_serve, the leader): the hooks are a pointer test
// on paths that dropped the WANT before, and one copy of a header at each retirement. No vote, lock or certificate
// rule changes; the bytes are checked by the follower against the signed order root exactly as a first copy is.
namespace archive_serve {
constexpr uint32_t SLOTS = 8;                 // ranges in flight a follower (a power of two)
constexpr uint64_t ASK_AGAIN_NS = 1000000000; // a host answer that never came: ask again
constexpr uint64_t QUIET_NS = 200000000;      // funded::RETRY_NS: a follower that has wanted nothing stale for this
                                              // long with its window sent is caught up; the window closes
constexpr uint32_t BURST = 64;                // fragments a follower's allowance can hold
struct Mailbox {  // mapped host memory; the card writes want_*, the host done_*
  uint32_t want_k1[N][SLOTS];   // range + 1 to load into replay slot (peer, slot)
  uint32_t want_seq[N][SLOTS];  // written after want_k1 (__threadfence_system between)
  uint32_t done_seq[N][SLOTS];  // the want_seq the host answered, written after its copy completed
  uint32_t done_size[N][SLOTS]; // bytes it copied (0: not in its archive)
};
enum Phase : uint32_t { EMPTY, ASKED, LOADED, ABSENT };
struct Slot { uint32_t k1, seq, phase, frames, cursor; uint64_t asked_at; };
__device__ Mailbox* box;            // null: off
__device__ uint8_t* replay;         // card memory, N * SLOTS * stride
__device__ uint32_t stride;
__device__ unsigned long long pending[N];  // receive -> owner: (k + 1) | hint << 32 | word << 33
__device__ unsigned long long pending_mask[N];
__device__ Slot slots[N][SLOTS];
__device__ uint32_t frontier1[N];          // the follower's newest archived want, + 1 (0: none)
__device__ uint32_t hint_k1[N], hint_word[N];
__device__ unsigned long long hint_bits[N];
__device__ uint32_t seq_next, rr_peer;
__device__ uint32_t work;                  // frames to send this turn (its owner sets it before the pump's barrier)
__device__ uint32_t active;                // a follower wanted something stale or has a window open: the owner looks
__device__ uint64_t last_want_at[N];
// The sender's pace a follower (fragments a millisecond, from the host: half the bridge's per-peer pace). The bridge
// queues a peer's datagrams behind its pacer and, once that queue is full, holds the card's whole ring (votes and
// proposals too) before it drops (udp_bridge.cc peer_tx_enqueue_raw): catch-up must stay under the pace, not test it.
__device__ uint32_t frames_per_ms;
__device__ uint64_t paced_at[N];
__device__ uint32_t tokens[N];
// [0] stale wants (source slot reused), [1] of them with archive serve on, [2] asks to the host, [3] bodies loaded,
// [4] absent (the host had none or the size differs), [5] frames sent, [6] whole-body replays, [7] hint frames,
// [8] asked again (no answer), [9] wrong size
__device__ unsigned long long stats[12];
// Retired ranges (the range ring): what serving them needs once the ring reused their slots.
constexpr uint32_t HEADERS = 2048;  // as many ranges as recovery keeps certificate ends (CERT_RING)
struct Header {
  uint32_t k1, size;     // range + 1 (0: empty), body bytes
  uint8_t id[32];        // the body's id on the wire (body_id)
  TermAnchor anchor;     // the proposal: its target anchor (k + 1), its range and the leader's signature
  TermRange range;
  uint8_t signature[64];
};
__device__ Header headers[HEADERS];
__device__ unsigned long long headers_kept, retired_wants, proposals_from_headers;

TC_FN const Header* header(uint32_t k) {
  const auto& h = headers[k % HEADERS];
  return *reinterpret_cast<const volatile uint32_t*>(&h.k1) == k + 1 ? &h : nullptr;
}
// Range k's body size and id: its own state while the ring holds it, else its retired header (0 / null: unknown).
TC_FN uint32_t size_of(uint32_t k) {
  if (range_ring::held(k)) return state.sizes[k];
  const auto* h = header(k);
  return h ? h->size : 0u;
}
TC_FN const uint8_t* id_of(uint32_t k) {
  if (range_ring::held(k)) return body_id(k);
  const auto* h = header(k);
  return h ? h->id : nullptr;
}
// The ordinary bulk path can serve range k: its state is held and its source slot is its own.
TC_FN bool ordinary(uint32_t k) { return range_ring::held(k) && source_holds(k); }

TC_FN uint8_t* slot_bytes(uint32_t peer, uint32_t s) {
  return replay + (uint64_t(peer) * SLOTS + s) * stride;
}

// A follower wants range k and the source ring no longer holds it (receive path, any receiving thread).
TC_FN void want(uint32_t peer, uint32_t k, bool hint = false, uint32_t word = 0, uint64_t mask = 0) {
  atomicAdd(&stats[0], 1ull);
  const uint8_t* id = id_of(k);
  if (!box || live.who || !peer || peer >= N || k >= live.published || !id) {
    FRAG_TRACE(id ? id : body_id(0), 0, peer, live.who, frag_trace::ARCHIVE_WANT);
    return;
  }
  atomicAdd(&stats[1], 1ull);
  FRAG_TRACE(id, 1, peer, live.who, frag_trace::ARCHIVE_WANT);
  if (hint) atomicExch(&pending_mask[peer], static_cast<unsigned long long>(mask));
  __threadfence();
  atomicExch(&pending[peer], static_cast<unsigned long long>(
      uint64_t(k + 1) | (uint64_t(hint) << 32) | (uint64_t(word & 0x7fffffu) << 33)));
  __threadfence();
  atomicExch(&active, 1u);
}

// A WANT whose id names no range this ring holds (receive path, the leader): a retired range's, if its header says
// so (the slot id carries its range in its first word: no search). Consumed (true) when it names a kept header.
TC_FN bool retired_want(uint32_t peer, const uint8_t* id, uint32_t total, const uint8_t* payload) {
  if (!box || live.who || !RANGE_RING_ON) return false;
  const uint32_t k = auth::read32(id);
  const auto* h = header(k);
  if (!h || range_ring::held(k) || !equal(h->id, id, 32)) return false;
  atomicAdd(&retired_wants, 1ull);
  if (total == 1 && !payload[0]) { want(peer, k); return true; }
  if (total == 20 && auth::read32(payload) == 6 && auth::read32(payload + 4) == h->size) {  // mixed_extent::KIND
    want(peer, k, true, auth::read32(payload + 8),
         uint64_t(auth::read32(payload + 12)) | (uint64_t(auth::read32(payload + 16)) << 32));
    return true;
  }
  return false;
}

TC_FN void ask(uint32_t peer, uint32_t s, uint32_t r, uint64_t now) {
  auto& slot = slots[peer][s];
  slot.k1 = r + 1; slot.seq = ++seq_next; slot.phase = ASKED; slot.frames = 0; slot.cursor = 0; slot.asked_at = now;
  *reinterpret_cast<volatile uint32_t*>(&box->want_k1[peer][s]) = r + 1;
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(&box->want_seq[peer][s]) = slot.seq;
  __threadfence_system();
  ++stats[2];
}

// The owner (thread 0, every transfer()): take the newest want of each follower, keep its window of ranges asked
// of the host and loaded, and say whether anything is left to send.
TC_FN void turn() {
  if (!box || live.who) return;
  // No follower behind (the normal case): one load a turn. want() raises `active` after its request; the owner
  // lowers it before it looks, and raises it again while a window or a hint is left, so no request is missed.
  if (!*reinterpret_cast<const volatile uint32_t*>(&active)) {
    if (work) work = 0;
    return;
  }
  atomicExch(&active, 0u);
  __threadfence();
  const uint64_t now = now_ns();
  uint32_t ready = 0;
  for (uint32_t peer = 1; peer < N; ++peer) {
    const unsigned long long v = atomicExch(&pending[peer], 0ull);
    if (v) {
      const uint32_t k = uint32_t(v) - 1, s = k % SLOTS;
      frontier1[peer] = k + 1;
      last_want_at[peer] = now;
      auto& slot = slots[peer][s];
      if (slot.k1 == k + 1 && slot.phase == ABSENT) slot.k1 = 0;  // ask the host again
      if (slot.k1 == k + 1 && slot.phase == LOADED) {
        if ((v >> 32) & 1) {
          const uint64_t mask = atomicExch(&pending_mask[peer], 0ull);
          const uint32_t word = uint32_t(v >> 33);
          if (hint_k1[peer] != k + 1 || hint_word[peer] != word) { hint_k1[peer] = k + 1; hint_word[peer] = word; hint_bits[peer] = 0; }
          hint_bits[peer] |= mask & repair_word_mask(slot.frames, word);
        } else if (slot.cursor >= slot.frames) {
          slot.cursor = 0; ++stats[6];  // a whole-body WANT again: the whole body again
        }
      }
    }
    const uint32_t f1 = frontier1[peer];
    if (!f1) continue;
    uint32_t left = 0;
    for (uint32_t r = f1 - 1; r < f1 - 1 + SLOTS && r < live.published; ++r) {
      if (ordinary(r)) break;  // from here the ring and the source ring hold the ranges: the ordinary path serves them
      const uint32_t s = r % SLOTS;
      auto& slot = slots[peer][s];
      if (slot.k1 != r + 1) { ask(peer, s, r, now); continue; }
      if (slot.phase == ASKED) {
        if (*reinterpret_cast<volatile uint32_t*>(&box->done_seq[peer][s]) == slot.seq) {
          __threadfence_system();
          const uint32_t size = *reinterpret_cast<volatile uint32_t*>(&box->done_size[peer][s]);
          if (size && size == size_of(r) && id_of(r)) {
            slot.phase = LOADED; slot.frames = transport::count(size); slot.cursor = 0; ++stats[3];
          } else {
            slot.phase = ABSENT; ++stats[size ? 9 : 4];
          }
        } else if (now - slot.asked_at >= ASK_AGAIN_NS) {
          ask(peer, s, r, now); ++stats[8];
        }
      }
      if (slot.phase == LOADED && slot.cursor < slot.frames) ++ready;
      if (slot.phase == ASKED || (slot.phase == LOADED && slot.cursor < slot.frames)) ++left;
    }
    // Caught up (or gone): nothing left in its window and no stale WANT for a while. A later one opens it again.
    if (!left && !hint_bits[peer] && now - last_want_at[peer] >= QUIET_NS) frontier1[peer] = 0;
    if (frames_per_ms) {
      if (!paced_at[peer] || now - paced_at[peer] >= 1000000000ull) { paced_at[peer] = now; tokens[peer] = BURST; }
      const uint64_t add = (now - paced_at[peer]) * frames_per_ms / 1000000ull;
      if (add) {
        tokens[peer] = uint32_t(min(uint64_t(BURST), tokens[peer] + add));
        paced_at[peer] = tokens[peer] == BURST ? now : paced_at[peer] + add * 1000000ull / frames_per_ms;
      }
    }
    if (hint_bits[peer]) {
      const auto& slot = slots[peer][(hint_k1[peer] - 1) % SLOTS];
      if (slot.k1 == hint_k1[peer] && slot.phase == LOADED) ++ready; else hint_bits[peer] = 0;
    }
  }
  work = ready;
  for (uint32_t peer = 1; peer < N; ++peer)
    if (frontier1[peer] || hint_bits[peer]) { atomicExch(&active, 1u); break; }
}

// The next fragment to send to peer, in range order from its frontier (hint bits first). False: none, or its
// allowance is spent.
TC_FN bool next(uint32_t peer, uint32_t& r, uint32_t& s, uint32_t& index) {
  if (frames_per_ms) {
    if (!tokens[peer]) return false;
    --tokens[peer];
  }
  if (hint_bits[peer]) {
    r = hint_k1[peer] - 1; s = r % SLOTS;
    const auto& slot = slots[peer][s];
    if (slot.k1 == r + 1 && slot.phase == LOADED) {
      const uint32_t bit = __ffsll(static_cast<long long>(hint_bits[peer])) - 1;
      hint_bits[peer] &= hint_bits[peer] - 1;
      index = hint_word[peer] * 64 + bit; ++stats[7];
      return true;
    }
    hint_bits[peer] = 0;
  }
  const uint32_t f1 = frontier1[peer];
  for (uint32_t i = 0; f1 && i < SLOTS && f1 - 1 + i < live.published; ++i) {
    r = f1 - 1 + i; s = r % SLOTS;
    auto& slot = slots[peer][s];
    if (slot.k1 != r + 1) break;
    if (slot.phase == LOADED && slot.cursor < slot.frames) { index = slot.cursor++; return true; }
    if (slot.phase != LOADED) break;  // in range order: wait for the host's copy of this one
  }
  if (frames_per_ms) ++tokens[peer];
  return false;
}

// Without the batched pump: one thread, a few fragments a turn.
TC_FN void send_scalar() {
  if (!box || live.who || !work) return;
  for (uint32_t n = 0; n < 8; ++n) {
    bool sent = false;
    for (uint32_t peer = 1; peer < N; ++peer) {
      uint32_t r, s, index;
      if (!next(peer, r, s, index)) continue;
      const uint8_t* id = id_of(r);
      if (!id || !emit(peer, slot_bytes(peer, s), size_of(r), id, index, false)) {
        if (index < slots[peer][s].frames && slots[peer][s].cursor == index + 1) --slots[peer][s].cursor;
        return;
      }
      FRAG_TRACE(id, index, 0, peer, frag_trace::ARCHIVE_SEND);
      ++stats[5]; sent = true;
    }
    if (!sent) return;
  }
}
}  // namespace archive_serve

// Host setup (the leader; fixed layout or range ring). out[0] = 1 accepted.
extern "C" __global__ void tc_term_archive_serve(archive_serve::Mailbox* box, uint8_t* replay, uint32_t stride,
                                                 uint32_t slots, uint32_t peers, uint32_t frames_per_ms,
                                                 uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 0;
  if (live.who || !state.configured || !box || !replay || !stride || (stride & 15) ||
      slots != archive_serve::SLOTS || peers != N || archive_serve::box) return;
  archive_serve::replay = replay;
  archive_serve::stride = stride;
  archive_serve::frames_per_ms = frames_per_ms;
  __threadfence();
  archive_serve::box = box;
  out[0] = 1;
}
extern "C" __global__ void tc_term_archive_serve_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = archive_serve::box != nullptr;
  for (uint32_t i = 0; i < 10; ++i) out[1 + i] = archive_serve::stats[i];
  out[11] = archive_serve::headers_kept; out[12] = archive_serve::retired_wants;
  out[13] = archive_serve::proposals_from_headers;
}
