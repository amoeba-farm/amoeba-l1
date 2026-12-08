#pragma once
#include "replica.cuh"

namespace tc::consensus {
#if TC_CATCHUP_DIAG
// Diagnostic only (read by tc_runtime_catchup_diag,
// no rule reads it): per validator, words CU_* below. A device global, so no
// structure's layout changes.
enum : uint32_t {
  CU_REJECT_KIND = 0,      // 0..15: messages accept_message refused, by message kind (0: no header)
  CU_NOT_ACTIVE = 16, CU_FROM_IGNORED, CU_BUSY, CU_DECODE, CU_NODE_ID, CU_NODE_SPAN, CU_NODE_VIEW,
  CU_DECISION_BAD, CU_HELD_BAD, CU_REEXEC, CU_SECTION, CU_EVICT,
  CU_SPAN_POSITION, CU_SPAN_PARENT, CU_SPAN_COUNT,  // the first span refusal: node position, parent position, count
  CU_COMMIT_STAGED, CU_COMMIT_REFUSED, CU_NODE_STAGED, CU_NODE_NO_ROOM,
  CU_SERVED, CU_SERVE_REQUESTS, CU_SERVE_NONE, CU_SERVE_WITHHELD, CU_ALL_IGNORED,
  CU_FETCH, CU_WALK_STEP, CU_FETCH_STORED, CU_WALK_TO_JOURNAL, CU_START_NOT_KEPT, CU_START_FULL,
  CU_SERVE_UNLOCATED = 46, CU_SERVE_OVERSIZE = 48, CU_SERVE_OVERSIZE_MAX, CU_SERVE_OVERSIZE_KIND,
  CU_FEED_REFUSED_HEAD = 51, CU_FEED_REFUSED_PART, CU_FEED_UNKNOWN, CU_RING_REFUSED, CU_FLOOR_SET, CU_FLOOR_AGE, CU_RING_SIZE,
  CU_START_DECIDED = 64, CU_CATCHUP_SPARE = 65,
  CU_LAST_REJECTED = 47, // the rejected count last seen (actor_step)
  CU_WORDS = 96 };
__device__ unsigned long long tc_cu_diag[8][CU_WORDS];
#define TC_CU(a, k) atomicAdd(&::tc::consensus::tc_cu_diag[(a).link.identity & 7][(k)], 1ull)
#define TC_CU_SET(a, k, v) (::tc::consensus::tc_cu_diag[(a).link.identity & 7][(k)] = (unsigned long long)(v))
#define TC_CU_GET(a, k) (::tc::consensus::tc_cu_diag[(a).link.identity & 7][(k)])
#else
#define TC_CU(a, k) ((void)0)
#endif
// Catch-up from a peer's journal (spec 4a.3).
//
// The journal store: this validator's own journal, the same opaque bytes the
// host writes and fsyncs, kept in device memory by this validator's kernel so
// that it can serve them to a validator that fell behind. Appended at each
// record's durable acknowledgement and at the replay of its own journal after
// a restart. The host allocates it once (provisioning) and never reads,
// selects or moves its contents. Nothing any validator decides reads its own
// store: replay does not depend on it. Its size is an allocation, not a rule;
// when it is full nothing more is appended and `full` says so (the named limit
// JOURNAL_STORE of the record; the way out, not built: the host reads older
// bytes back from the archive into the store on the kernel's request).
struct JournalMark { uint64_t position, sequence; }; // the first record at a new highest node position
struct JournalStore {
  uint8_t* bytes;          // records, back to back
  uint64_t* offsets;       // byte offset of each record, by sequence - first
  JournalMark* marks;      // ascending positions
  uint64_t capacity, used, offset_capacity, records, mark_capacity, mark_count, first, full;
  uint64_t served, pad[2];
};
static_assert(sizeof(JournalStore) % 16 == 0, "the store grows by 16s");
TC_FN bool node_record(uint32_t kind) { return kind == STORE_PREFIX || kind == LEADER_PROPOSAL || kind == CATCH_UP_NODE; }
// What a peer catching up is sent: nodes, decisions and held certificates.
// Votes, timeouts and halts are not (their contents are a validator's own).
#if TC_PROPOSAL_FRAGMENTS
// S5b B: a node's header (64) and fragment (65) records are served as they are.
TC_FN bool served_record(uint32_t kind) {
  return node_record(kind) || kind == DECISION || kind == HELD || kind == CATCH_UP_COMMIT ||
         kind == FRAG_HEAD_KIND || kind == FRAG_PART_KIND;
}
#else
TC_FN bool served_record(uint32_t kind) { return node_record(kind) || kind == DECISION || kind == HELD || kind == CATCH_UP_COMMIT; }
#endif
// Append one durable record (header, payload, footer as journaled).
TC_FN void store_append(JournalStore& st, const uint8_t* record, uint64_t length) {
  if (!st.bytes || st.full || length < journal::HEADER_BYTES + journal::FOOTER_BYTES) return;
  const uint64_t sequence = auth::read64(record + 72);
  if (st.records && sequence != st.first + st.records) { st.full = 2; return; } // not contiguous: stop, reported
  if (st.used > st.capacity || length > st.capacity - st.used || st.records >= st.offset_capacity) { st.full = 1; return; }
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: a node's header record is u32 64, then the command (kind first).
  const uint32_t head = auth::read32(record + 80) == FRAG_HEAD_KIND && auth::read32(record + 84) >= 28 ? 4u : 0u;
#if TC_CATCHUP_STREAM
  // TC_CATCHUP_STREAM: the command's kind
  // follows the header record's own u32 64. Read at the payload's start it is
  // that 64, never a node kind: no node record was ever marked, so
  // store_locate found nothing and serve_journal served nothing.
  const uint32_t kind = head ? auth::read32(record + journal::HEADER_BYTES + head) : auth::read32(record + 80),
                 payload = auth::read32(record + 84) - head;
#else
  const uint32_t kind = head ? auth::read32(record + journal::HEADER_BYTES) : auth::read32(record + 80),
                 payload = auth::read32(record + 84) - head;
#endif
  if (node_record(kind) && payload >= 24) {
    const uint64_t position = auth::read64(record + journal::HEADER_BYTES + head + 16);
#else
  const uint32_t kind = auth::read32(record + 80), payload = auth::read32(record + 84);
  if (node_record(kind) && payload >= 24) {
    // A node command's payload: kind u32, node market u32, view u64, position u64.
    const uint64_t position = auth::read64(record + journal::HEADER_BYTES + 16);
#endif
    if (!st.mark_count || position > st.marks[st.mark_count - 1].position) {
      if (st.mark_count == st.mark_capacity) { st.full = 1; return; }
      st.marks[st.mark_count++] = JournalMark{position, sequence};
    }
  }
  for (uint64_t i = 0; i < length; ++i) st.bytes[st.used + i] = record[i];
  if (!st.records) st.first = sequence;
  st.offsets[st.records++] = st.used; st.used += length;
}
// The sequence of the first node record at or above `position` (0: none).
TC_FN uint64_t store_locate(const JournalStore& st, uint64_t position) {
  uint64_t lo = 0, hi = st.mark_count;
  while (lo < hi) { auto mid = lo + (hi - lo) / 2; if (st.marks[mid].position >= position) hi = mid; else lo = mid + 1; }
  return lo < st.mark_count ? st.marks[lo].sequence : 0;
}
// The first record to serve at or after `sequence`: its sequence, or 0.
TC_FN uint64_t store_next(const JournalStore& st, uint64_t sequence, const uint8_t*& record) {
  if (!st.bytes || !st.records || sequence < st.first) return 0;
  for (uint64_t i = sequence - st.first; i < st.records; ++i) {
    const uint8_t* at = st.bytes + st.offsets[i];
    if (served_record(auth::read32(at + 80))) { record = at; return st.first + i; }
  }
  return 0;
}

// The catch-up executor of a validator that fell behind: a tree of headers and
// events rooted at its committed node, filled from peers' journals. Never
// journaled; it only chooses what the validator journals (CATCH_UP_NODE, then
// the commit), and the replica checks those again.
#if TC_CATCHUP_DEEP
// The positions a node record spans after its
// parent's, by the rule check_history holds every node to (history.cuh): with
// format B and maker slots its placement point takes one before its events.
TC_FN uint64_t catchup_span(uint32_t count) {
#if TC_FORMAT_B && TC_MAKER_SLOTS && !defined(TC_BREAK_CATCHUP_SPAN)
  return uint64_t(count) + 1;
#else
  return count;  // TC_BREAK_CATCHUP_SPAN (broken build): m2's rule, the events alone
#endif
}
#endif
template<uint32_t N, uint32_t H, uint32_t B> struct CatchUp {
  struct Entry {
    Node node;
    uint32_t count, source;   // with the header: 160 bytes
#if TC_STREAM_RING
    EventSpan events;         // in the validator's stream ring (event_ring.cuh)
#else
    auth::Request events[H];
#endif
#if TC_MAKER_SLOTS
    // The node's slot section as recorded (CATCH_UP_NODE carries it to admit).
    uint32_t section_len, section_pad[3];
    uint8_t section[(slots::SECTION_MAX_BYTES + 15) / 16 * 16];
#endif
  };
  Entry entries[B];          // entries[0]: the committed node (header only)
  Command<N,H> parsed, staged;
  struct alignas(16) Proof { Certificate<N> prepare, commit; } proof; // a fast-key stretch's decision
  uint64_t next[(N + 1) / 2 * 2]; // per peer: the next record sequence to ask for (0: find my base)
  uint64_t target_view, target_pad; // the highest view of a commit certificate verified
  uint8_t target_id[32];            // and the node it decided
  uint32_t count, active, ignored, stretch; // stretch: 0 none, 1 fast-key, 2 Falcon
  uint32_t path[B];
  uint32_t path_length, path_at, base_pad[2];
  // Counts (diagnostic; no rule reads them).
  uint64_t activations, exits, requests, records, nodes, decisions, covers, staged_nodes;
  uint64_t fast_commits, falcon_commits, evictions, refused, not_kept, below_floor, stale, pad;
  uint64_t fast_nodes, falcon_nodes; // nodes committed by each kind of certificate
  // The node a certificate made from this validator's own checkpoint book was
  // last tried for (catchup_own): not built again for the same node.
  uint8_t own_tried[32];
#if TC_CATCHUP_AHEAD
  // TC_CATCHUP_AHEAD (off): records taken while a stretch is being
  // staged. A fast-key decision met then is kept here (the newest), and starts the next stretch when this one ends.
  Proof pending; uint32_t pending_valid, ahead_pad[3];
  uint64_t ahead_nodes, ahead_decisions, ahead_busy, ahead_pad2;  // taken while busy; refused while busy (full)
#endif
};
#if TC_MAKER_SLOTS
// A node record's slot section kept with its executor entry, and given back to
// the CATCH_UP_NODE command made from the entry (admit checks it against the
// node's hash). False: a length no section can have.
template<uint32_t N, uint32_t H, typename Entry>
TC_FN bool catchup_keep_section(Entry& e, const Command<N,H>& cmd) {
  if (cmd.section_len > slots::SECTION_MAX_BYTES) return false;
  e.section_len = cmd.section_len;
  for (unsigned i = 0; i < cmd.section_len; ++i) e.section[i] = cmd.section[i];
  return true;
}
template<uint32_t N, uint32_t H, typename Entry>
TC_FN void catchup_give_section(Command<N,H>& cmd, const Entry& e) {
  cmd.section_len = e.section_len;
  for (unsigned i = 0; i < e.section_len; ++i) cmd.section[i] = e.section[i];
}
#endif
} // namespace tc::consensus
