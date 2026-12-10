#pragma once
// Row proofs (docs/receipts.md): what a client needs to check
// each reply row it gets against its range's certified receipt root. Fixed layout shared by the execution sink and
// the ordering module of the leader, in one CUDA context, the way the result board (core_b_result_board.cuh) is.
// The sink, which holds no keys and has the receipts, writes every executed range's proofs here, already encoded
// as the datagrams the client gets; the ordering module sends them to each row's client (TC_OPEN_CLIENTS) or to
// the registered client, before the range's first reply datagram, and again with any repaired frame. This header
// is byte-identical in pinned/sink/tests and pinned/ordering/tests. Built in only with TC_CB_ROW_PROOFS=1.
//
// A row's receipt leaf (format_b_model.py receipt_leaf / event_leaf / outcome_head, commitment/format_b.cuh):
//   event   = H("amoeba/tensor/event-leaf/b1" || request id || fills (24 B each) || outcome head (32 B))
//   leaf    = H("amoeba/tensor/receipt-leaf/b1" || event || arrival u64 || ring slot u32)
// request id = H("amoeba/tensor/request/v1" || the request's signed bytes: header and body, 104 + body size);
// outcome head = position u64, status, reason, 0 u16, fills u32, filled u32, rested u32, notional u64, all taken
// from the compact reply row (TC/api-result/v2), so a row that was changed no longer hashes to its leaf.
// The range's receipt root is the RFC 6962 tree (merkle-node/v2) over the leaves of its applied rows in position
// order (core_b_exec.cuh), the root the result certificate signs. A refused row has no leaf and no proof.
//
// Datagram (one part; little endian):
//   "TC/api-proof/v1" (16, zero padded) | k u32 | row u32 (the row's index in range k, as in the reply)
//   | part u16 | parts u16 | leaf u32 (index in the receipt tree) | leaves u32 (the tree's width) | ring slot u32
//   | arrival u64 | fills u32 (the row's) | fill_first u32 | fill_count u32 (this part's) | depth u32
//   | fill_count x FillRecord (maker position u64, maker account u32, price u32, qty u32, 0 u32)
//   | depth x 32 (the audit path, leaf to root, RFC 6962 2.1.1; part 0 carries it, later parts 0)
// A row with more fills than one datagram holds goes in parts (the fills in order); the path is in part 0.
//
// Batched (TC/api-proof/v2, the default since 30 November: the per-row datagrams capped the leader near 121k rows/s):
// a range's rows go to each client in batches. The rows of one client in one window of WINDOW consecutive rows are
// packed, in row order, into as few datagrams as fit; each datagram proves all its rows at once against the root
// with one multi-proof (the fewest tree nodes that, with its rows' leaves, rebuild the root) and stands alone: a
// lost datagram costs only its own rows (a repair sends it again). Datagram (little endian):
//   "TC/api-proof/v2" (16, zero padded) | k u32 | leaves u32 (the tree's width) | rows u16 | nodes u16 | 0 u32
//   | rows x (row u32 | leaf u32 (index in the receipt tree, rising) | ring slot u32 | fills u32 | arrival u64
//             | receipt leaf 32 | fills x FillRecord)
//   | nodes x 32 (the multi-proof, in the order the verifier takes them: level by level from the leaves up, left to
//     right in a level; at each level every known node pairs with its known sibling, else takes the next node of
//     the proof as its sibling, else (the level's last node, no sibling) goes up as it is; row_proofs.py
//     multiproof_root)
// A row counts when its receipt leaf, recomputed from the client's request, the reply row and this entry, is the
// entry's leaf, and the entries' leaves and the nodes rebuild the certified root. A row whose entry and proof
// would not fit one datagram alone (about 29 fills or more) goes as TC/api-proof/v1 parts, as before.
//
// Worm VM v2 rows (TC/api-proof/v3, TC_WORM_VM only; docs/worm.md): an
// applied v2 row (kinds 19-23 with control 0: an upload part, REGISTER, CONTROL, the leader's TICK, WORM_FUND) has an
// event leaf that binds H(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || the manifest head after the row) in
// place of its request id (worm/worm_vm_auth.cuh worm_vm_leaf_at). The sink keeps each such head by position
// (worm/worm_vm_proof.cuh) and batches these rows apart from a client's other rows, as TC/api-proof/v3: the v2 datagram
// with V3_EXTRA bytes after each entry's receipt leaf (before its fill records, of which a v2 row has none):
//   | head 32 (the manifest head the row's leaf bound) | number u64 | time u64
// number and time are a TICK's two leader fields (its header's nonce and its body's first 8 bytes: the operator, its
// client, never had its bytes and rebuilds the row from them; row_proofs.py leader_row_request), 0 for any other row.
// A row whose head the sink no longer holds, or whose leaf the head does not remake, goes without proof
// (UNPROVEN_ROWS), as any row whose leaf does not check. A TICK's placements (positions P + 1 .. P + n, no rows) are
// leaves of the tree after the TICK's (receipt_leaf(placement_leaf(P, j), the TICK's arrival and slot)).
//
// Off the execution path (since 30 November): the sink's execution job only copies
// what a range's proofs are built from (its rows, fills, arrival notes, request heads, row clients) into a small
// ring, and a separate pass on its own stream builds them, so the next range never waits on proof building. A span
// is published (stamp = k + 1) only once range k's replies are released to the ordering module (the outbox's
// produced passes k) AND the build of k's last execution is done, whichever comes second; then `settled` says the
// sink has decided range k: settled[k % SLOTS] == k + 1 with no valid span means k goes without proofs (counted).
// Until range k is settled the ordering module holds k's replies (they never leave before their proofs).
#include <stdint.h>
namespace tc::consensus::coreb::row_proofs {
#if TC_CB_TERM_EXTENDED_CORPUS
constexpr uint32_t SLOTS = 2049;
#elif TC_CB_TERM_LONG_CORPUS
constexpr uint32_t SLOTS = 513;
#else
constexpr uint32_t SLOTS = 129;
#endif
constexpr uint32_t HEAD = 64, FILL = 24, HASH = 32, PAYLOAD = 1200;  // PAYLOAD: transport::FRAGMENT_BYTES
constexpr uint32_t BATCH_HEAD = 32, ENTRY = 56, WINDOW = 256, BATCH_ROWS = 64;  // TC/api-proof/v2
#if TC_WORM_VM
constexpr uint32_t V3_EXTRA = 48;  // TC/api-proof/v3: head 32, number u64, time u64 after a v2 row's entry
#endif
constexpr uint32_t NONE = 0xffffffffu;
// One datagram of a span: the first and last rows it proves (one client's, in one window), where its payload
// starts (bytes from the span's start), its length. Parts are in window order (repair_proofs searches by window).
struct Part { uint32_t row, offset, length, last; };
// Range k's proofs: valid when stamp == k + 1 and the arena has not been written past them since
// (Board.written - offset <= capacity). `bytes`: the part table (parts x 16) then the payloads.
struct Span { uint32_t stamp, parts; uint64_t offset, bytes; };
// SKIPPED: ranges whose inputs did not fit the pass's ring (no proofs); SUPERSEDED: builds of an execution a later one
// replaced (a discarded private range); LATE: ranges whose replies were released before their proofs were built
// (the replies waited on the pass); SNAPSHOT_NS: what the execution job spent copying the pass's inputs.
enum Count : uint32_t {
  RANGES, ROWS, PARTS, BYTES, UNPROVEN_ROWS, ROOT_MISMATCH, ARENA_FULL, FILL_OVERFLOW, TAMPERED, BUILD_NS,
  SKIPPED, SUPERSEDED, LATE, SNAPSHOT_NS, COUNTS
};
// The arena follows the board in the same allocation: `capacity` bytes, written as a ring (a span never wraps:
// it starts at 0 when it would not fit before the end). The sink keeps a span from overwriting one the ordering
// module has not finished sending (the API outbox's `released`).
struct Board {
  uint64_t capacity, written;
  uint32_t produced, pad;
  // The ordering module's open-client table (core_b_external_api_clients.cuh open_clients::to and owner), set by
  // it on attach (tc_term_row_proofs): the sink batches each range's rows by client. Null: one client (closed).
  const uint64_t* clients;
  const uint32_t* owners;
  uint32_t client_slots, client_rows;
  unsigned long long counts[COUNTS];
  Span spans[SLOTS];
  uint32_t settled[SLOTS];  // k + 1 once range k's proofs are decided (published, or none), written after its stamp
  uint32_t pad2;
};
__device__ inline uint8_t* arena(Board* b) { return reinterpret_cast<uint8_t*>(b) + sizeof(Board); }
__device__ inline const uint8_t* arena(const Board* b) { return reinterpret_cast<const uint8_t*>(b) + sizeof(Board); }
static_assert(sizeof(Part) == 16 && sizeof(Span) == 24 && sizeof(Board) % 8 == 0, "row proof board layout");
} // namespace tc::consensus::coreb::row_proofs
