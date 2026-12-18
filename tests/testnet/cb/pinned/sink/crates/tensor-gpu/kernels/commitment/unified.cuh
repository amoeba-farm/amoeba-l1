// The unified engine's commitments (slice U2): the exact format of the unified contract
// section 13 ("the format"). The engine root binds the engine header, the accounts tree (the rows, 16 a leaf) and the
// sections tree (the directory: a free entry is the zero leaf, a live one binds its section's root, a retired one the
// final root RETIRE kept); a section's root binds its header, its two level trees (today's leaves) and its positions
// tree (net_lots and the range word, 16 accounts a leaf). Two forms, as spot's s1/s2: u1 over the v2 level leaves, u2
// over the chunked v3 ones (a TC_CHUNKED_LEVELS build).
//
//   engine_root_full(e, out, parts)            the definition: every leaf hashed from the state, nothing kept
//   engine_root_kept(e, k, out, parts, tag)    the same 32 bytes from kept trees: only marked leaves and their
//                                              ancestors are hashed; trees that do not describe the state are rebuilt
//   apply_request_kept, apply_import_kept, place_kept
//                                              one event with the kept trees following it (U1's Touched marks)
//   root_step, engine_root_steps               engine_root_kept's bytes by many workers in steps (the sink's grid)
//   kept_mark(k, e, touched)                   the marks alone, for a caller that runs a batch of events itself
//   row_proof, position_proof, verify_row, verify_position, engine_seal
//                                              the proofs: a row's path in the accounts tree; a position's path in
//                                              the sections tree, then in its section's positions tree
//   section_root(e, s, out)                    one live section's root, hashed whole: RETIRE's final root
//                                              (tc/unified.cuh declares it; every TC_UNIFIED build includes this file)
// A futures section's positions are its futures slot's (tc/unified.cuh, contract 18), a spot section's all zero: its
// positions root is the all-zero tree's, the same bytes as before, kept once a process (zero_positions_root), never in a
// tree of the state's.
// The wiring into the auth state root (protocol/auth/commitment.cuh seal(): the engine root where the market root goes)
// is the next slice's.
//
// One file in both pinned copies, byte for byte. It uses only what both trees' tree.cuh and state_commitment.cuh
// have: sha_update (TC_SHA_FAST there is the same bytes, faster), hash helpers, node_hash, Tree, tree_refresh,
// Accumulator and verify_inclusion. Every hasher here is out of line and stages its integers in its own output buffer
// (format_b.cuh's style, the CUDA 12.8/12.9 hazard of commitment/market.cuh's chunked levels).
//
// Broken builds (traffic/unified_fuzz.py --mutants; predictions in its docstring): TC_BREAK_U_RETIRED_LIVE,
// TC_BREAK_U_PATH_SIBLING.
#pragma once
#include "tree.cuh"
#if !TC_UNIFIED
#error "commitment/unified.cuh is the unified engine's (TC_UNIFIED)"
#endif

namespace tc::uni {
// ---- Shapes (contract 13) ----------------------------------------------------------------------------------------------
constexpr uint32_t GROUP = 16;  // accounts or prices a leaf: a format constant, bound into every root
constexpr uint32_t ACCOUNT_GROUPS = ACCOUNTS / GROUP, LEVEL_GROUPS = TICKS / GROUP;
constexpr uint32_t pow2_at_least(uint32_t n) { return n <= 1 ? 1 : 2 * pow2_at_least((n + 1) / 2); }
constexpr uint32_t log2_of(uint32_t n) { return n <= 1 ? 0 : 1 + log2_of(n / 2); }
// The sections tree's leaves: the least power of two at or above the directory (and at least two, a tree's shape).
constexpr uint32_t DIRECTORY_LEAVES = pow2_at_least(DIRECTORY < 2 ? 2 : DIRECTORY);
constexpr uint32_t ACCOUNT_DEPTH = log2_of(ACCOUNT_GROUPS), DIRECTORY_DEPTH = log2_of(DIRECTORY_LEAVES);
constexpr uint32_t PEAKS = 16;  // the stream folds' peaks: leaf counts below 2^16
static_assert(ACCOUNTS % GROUP == 0 && TICKS % GROUP == 0, "leaves cover whole groups");
static_assert(ACCOUNT_GROUPS >= 2 && (ACCOUNT_GROUPS & (ACCOUNT_GROUPS - 1)) == 0, "the accounts tree is perfect");
static_assert((LEVEL_GROUPS & (LEVEL_GROUPS - 1)) == 0, "the level trees are perfect");
static_assert(ACCOUNT_GROUPS < (1u << PEAKS) && DIRECTORY_LEAVES < (1u << PEAKS), "the folds' peaks cover the trees");

alignas(4) TC_CONST char ACCOUNT_LEAF_U1[32] = "amoeba/tensor/account-leaf/u1";
alignas(4) TC_CONST char POSITIONS_LEAF_U1[32] = "amoeba/tensor/positions-leaf/u1";
alignas(4) TC_CONST char DIRECTORY_LEAF_U1[32] = "amoeba/tensor/directory-leaf/u1";
#if TC_CHUNKED_LEVELS
alignas(4) TC_CONST char SECTION_STATE[32] = "amoeba/tensor/section-state/u2";
alignas(4) TC_CONST char ENGINE_STATE[32] = "amoeba/tensor/engine-state/u2";
#else
alignas(4) TC_CONST char SECTION_STATE[32] = "amoeba/tensor/section-state/u1";
alignas(4) TC_CONST char ENGINE_STATE[32] = "amoeba/tensor/engine-state/u1";
#endif
alignas(4) TC_CONST char LEVELS_LEAF_V2[32] = "amoeba/tensor/levels-leaf/v2";
alignas(4) TC_CONST char LEVEL_CHUNK_V3[32] = "amoeba/tensor/level-chunk/v3";
alignas(4) TC_CONST char QUEUE_NODE_V3[32] = "amoeba/tensor/queue-node/v3";
alignas(4) TC_CONST char LEVELS_LEAF_V3[32] = "amoeba/tensor/levels-leaf/v3";

using merkle::b::put_le;

// ---- Leaves -----------------------------------------------------------------------------------------------------------
// account_leaf(g): the label, g, then the 16 rows' bytes as they lie: Row is the format's 48 bytes (usdc, amba,
// usdc_received, usdc_sent, amba_received, amba_sent), little-endian, no padding.
static __device__ __noinline__ void account_leaf(const Engine* e, uint32_t g, uint8_t* out) {
  static_assert(sizeof(Row) == 48 && offsetof(Row, usdc) == 0 && offsetof(Row, amba) == 8 &&
                offsetof(Row, usdc_received) == 16 && offsetof(Row, usdc_sent) == 24 &&
                offsetof(Row, amba_received) == 32 && offsetof(Row, amba_sent) == 40, "the row is the leaf's bytes");
  Sha256 h; sha_init(&h); sha_update(&h, ACCOUNT_LEAF_U1, 32);
  put_le(out, g, 4); sha_update(&h, out, 4);
  sha_update(&h, e->rows + g * GROUP, GROUP * sizeof(Row));
  sha_final(&h, out);
}
// positions_leaf(g): the label, g, then for each of the 16 accounts net_lots i64 and the range word u32 (`p` null: a
// spot section's, every word zero).
static __device__ __noinline__ void positions_leaf(const Positions* p, uint32_t g, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, POSITIONS_LEAF_U1, 32);
  put_le(out, g, 4); sha_update(&h, out, 4);
  for (uint32_t a = g * GROUP; a < (g + 1) * GROUP; ++a) {
    put_le(out, p ? uint64_t(p->net_lots[a]) : 0, 8); put_le(out + 8, p ? p->range[a] : 0, 4); sha_update(&h, out, 12);
  }
  sha_final(&h, out);
}
// The positions root of a section with no position words (a spot section's), folded whole.
static __device__ __noinline__ void zero_positions_fold(uint8_t* out) {
  uint8_t leaf[32];
  merkle::Accumulator<PEAKS> fold;
  merkle::transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g) { positions_leaf(nullptr, g, leaf); merkle::transcript_append(fold, leaf); }
  merkle::transcript_tree(fold, out);
}
// The same root, hashed once a process (a constant of ACCOUNTS: the kept form's every spot section root takes it; the
// full form folds it afresh, so the fuzz's kept-against-full check covers this copy). Not in any state, not banked.
__device__ uint8_t zero_positions_bytes[32];
__device__ uint32_t zero_positions_known;
TC_FN const uint8_t* zero_positions_root() {
  if (!*reinterpret_cast<volatile uint32_t*>(&zero_positions_known)) {
    zero_positions_fold(zero_positions_bytes);
#ifdef __CUDA_ARCH__
    __threadfence();
#endif
    *reinterpret_cast<volatile uint32_t*>(&zero_positions_known) = 1;
  }
  return zero_positions_bytes;
}
// A level's resting orders, the walk bounded (a broken list is refused by book_sound before any root reads it; the
// bound keeps RETIRE's final root, which reads an empty book, safe whatever the memory holds).
static __device__ __noinline__ uint32_t level_count(const Section* s, uint32_t side, uint32_t price) {
  uint32_t count = 0;
  for (uint32_t at = s->levels[side][price].head; at < ORDERS && count < ORDERS; at = s->orders[at].next) ++count;
  return count;
}
#if TC_CHUNKED_LEVELS
// u2: today's chunked levels (commitment/market.cuh, label v3), on a section's book. A level's FIFO in chunks of CHUNK
// records by queue rank, each chunk H("level-chunk/v3" || side || price || c || n || n x (position u64 || account u32 ||
// remaining u32)); the level's value the RFC 6962-shaped tree over its chunks with queue-node/v3 nodes, or 32 zero
// bytes when empty; the leaf H("levels-leaf/v3" || side || group || 16 x (count u32 || queue root)).
constexpr uint32_t CHUNK = 32, QUEUE_PEAKS = log2_of(ORDERS / CHUNK) + 1;
static_assert(ORDERS / CHUNK < (1u << QUEUE_PEAKS), "one peak per bit of a level's chunk count");
static __device__ __noinline__ uint32_t chunk_digest_v3(const Section* s, uint32_t side, uint32_t price, uint32_t c,
                                                        uint32_t first, uint32_t n, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, LEVEL_CHUNK_V3, 32);
  put_le(out, side, 4); put_le(out + 4, price, 4); put_le(out + 8, c, 4); put_le(out + 12, n, 4);
  sha_update(&h, out, 16);
  uint32_t at = first;
  for (uint32_t j = 0; j < n; ++j) {
    const Order& o = s->orders[at];
    put_le(out, o.position, 8); put_le(out + 8, o.account, 4); put_le(out + 12, o.remaining, 4);
    sha_update(&h, out, 16);
    at = o.next;
  }
  sha_final(&h, out);
  return at;
}
static __device__ __noinline__ void queue_node_v3(const uint8_t* left, const uint8_t* right, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, QUEUE_NODE_V3, 32);
  sha_update(&h, left, 32); sha_update(&h, right, 32); sha_final(&h, out);
}
static __device__ __noinline__ void queue_root_v3(const Section* s, uint32_t side, uint32_t price, uint32_t count,
                                                  uint8_t* out) {
  uint8_t peaks[QUEUE_PEAKS][32];
  uint32_t done = 0, at = s->levels[side][price].head;
  const uint32_t chunks = (count + CHUNK - 1) / CHUNK;
  for (uint32_t c = 0; c < chunks; ++c) {
    const uint32_t n = count - CHUNK * c < CHUNK ? count - CHUNK * c : CHUNK;
    at = chunk_digest_v3(s, side, price, c, at, n, out);
    uint32_t b = 0;
    for (; (done >> b) & 1; ++b) queue_node_v3(peaks[b], out, out);
    merkle::copy32(peaks[b], out);
    ++done;
  }
  if (!done) { for (int i = 0; i < 32; ++i) out[i] = 0; return; }
  uint32_t b = 0;
  while (!((done >> b) & 1)) ++b;
  merkle::copy32(out, peaks[b]);
  for (++b; b < QUEUE_PEAKS; ++b)
    if ((done >> b) & 1) queue_node_v3(peaks[b], out, out);
}
static __device__ __noinline__ void levels_leaf(const Section* s, uint32_t side, uint32_t g, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, LEVELS_LEAF_V3, 32);
  put_le(out, side, 4); put_le(out + 4, g, 4); sha_update(&h, out, 8);
  for (uint32_t price = g * GROUP; price < (g + 1) * GROUP; ++price) {
    const uint32_t count = level_count(s, side, price);
    put_le(out, count, 4); sha_update(&h, out, 4);
    queue_root_v3(s, side, price, count, out);
    sha_update(&h, out, 32);
  }
  sha_final(&h, out);
}
#else
// u1: today's v2 level leaf: H("levels-leaf/v2" || side || group || for each of 16 prices: count u32 || count x
// (position u64 || account u32 || remaining u32)), FIFO order.
static __device__ __noinline__ void levels_leaf(const Section* s, uint32_t side, uint32_t g, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, LEVELS_LEAF_V2, 32);
  put_le(out, side, 4); put_le(out + 4, g, 4); sha_update(&h, out, 8);
  for (uint32_t price = g * GROUP; price < (g + 1) * GROUP; ++price) {
    const uint32_t count = level_count(s, side, price);
    put_le(out, count, 4); sha_update(&h, out, 4);
    uint32_t at = s->levels[side][price].head;
    for (uint32_t j = 0; j < count; ++j) {
      const Order& o = s->orders[at];
      put_le(out, o.position, 8); put_le(out + 8, o.account, 4); put_le(out + 12, o.remaining, 4);
      sha_update(&h, out, 16);
      at = o.next;
    }
  }
  sha_final(&h, out);
}
#endif
// The directory leaf of a listed entry: the label, the entry's index, market, kind and state, and its root (the
// section's for a live entry, the final root for a retired one). `root` must not be `out`.
static __device__ __noinline__ void directory_leaf(uint32_t i, const DirEntry& d, const uint8_t* root, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, DIRECTORY_LEAF_U1, 32);
  put_le(out, i, 4); put_le(out + 4, d.market, 4); put_le(out + 8, d.kind, 4); put_le(out + 12, d.state, 4);
  sha_update(&h, out, 16); sha_update(&h, root, 32);
  sha_final(&h, out);
}

// ---- Roots ------------------------------------------------------------------------------------------------------------
// A section's root from its three trees' roots: the label, the header words (with TC_UNIFIED_SPOT_HOUSE the house's
// five after the ranges', contract 21.6), the sizes and live, then the roots of the bids, the asks and the positions
// (none of them `out`).
static __device__ __noinline__ void section_seal(const Section* s, const uint8_t* bids, const uint8_t* asks,
                                                 const uint8_t* positions, uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, SECTION_STATE, 32);
  put_le(out, s->market, 4); put_le(out + 4, s->kind, 4); put_le(out + 8, s->executed, 8);
  put_le(out + 16, s->product, 4); put_le(out + 20, s->expiry, 8); sha_update(&h, out, 28);
  put_le(out, s->words[0], 8); put_le(out + 8, s->words[1], 8); put_le(out + 16, s->words[2], 8); sha_update(&h, out, 24);
  put_le(out, s->roll_lots[0], 8); put_le(out + 8, s->roll_lots[1], 8);
  put_le(out + 16, s->roll_ticks[0], 8); put_le(out + 24, s->roll_ticks[1], 8); sha_update(&h, out, 32);
  put_le(out, s->rolls, 8); put_le(out + 8, s->record.phase, 4); put_le(out + 12, s->record.source, 4);
  put_le(out + 16, s->record.n, 8); put_le(out + 24, s->record.value, 8); sha_update(&h, out, 32);
  put_le(out, s->record.k, 8); put_le(out + 8, s->record.s, 8); sha_update(&h, out, 16);
  put_le(out, s->credit_owner, 4); put_le(out + 4, s->credit_limit, 8); put_le(out + 12, s->short_d, 8);
  put_le(out + 20, s->short_r, 8); sha_update(&h, out, 28);
  put_le(out, s->oracle_in, 8); put_le(out + 8, s->oracle_out, 8); put_le(out + 16, s->range_ed, 8);
  put_le(out + 24, s->range_eu, 8); sha_update(&h, out, 32);
  put_le(out, s->range_sigma, 4); put_le(out + 4, s->range_spread_bps, 4); sha_update(&h, out, 8);
#if TC_UNIFIED_SPOT_HOUSE
  // Contract 21.6: the house's words after the ranges' (every section; a futures section's zero).
  put_le(out, s->house_target, 8); put_le(out + 8, s->house_ref, 8); put_le(out + 16, s->house_ref_n, 8);
  put_le(out + 24, s->house_ref_t, 8); sha_update(&h, out, 32);
  put_le(out, s->house_frozen, 4); sha_update(&h, out, 4);
#endif
  put_le(out, TICKS, 4); put_le(out + 4, ORDERS, 4); put_le(out + 8, ACCOUNTS, 4); put_le(out + 12, GROUP, 4);
  put_le(out + 16, s->live, 4); sha_update(&h, out, 20);
  sha_update(&h, bids, 32); sha_update(&h, asks, 32); sha_update(&h, positions, 32);
  sha_final(&h, out);
}
#if TC_UNIFIED_WORM_VM
// With the engine's worm (docs/worm.md 6.8, stage 2b) the engine root also binds
// the bank, once it is open: engine_seal_rows is the seal below (the label, the header, the sizes, the two roots), and
//   engine root = sha256(pad32("amoeba/tensor/engine-worm/v1") || that seal || the bank's manifest head || its subroot)
// (coreb manifest_head over the live manifest: every owner's funds, allocation, registry entry with its ownership
// index, basis and state, the staged parts, the mark; coreb subroot: the active worms' headers and states, the futures
// seal's fold). `head`: the manifest head when the caller formed it (root_step's chunks on the grid); null: hashed
// here on one thread. A bank never opened: the seal alone, as before (unified_commitment_model.engine_worm_fold).
// Broken build (traffic/unified_worm_fuzz.py --mutants): TC_BREAK_UW_SEAL_SUBROOT (the subroot left out).
alignas(4) TC_CONST char ENGINE_WORM[32] = "amoeba/tensor/engine-worm/v1";
static __device__ __noinline__ void engine_seal_rows(const Engine* e, const uint8_t* accounts, const uint8_t* sections,
                                                     uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, ENGINE_STATE, 32);
  put_le(out, e->executed, 8); put_le(out + 8, e->total_usdc, 8); put_le(out + 16, e->total_amba, 8);
  sha_update(&h, out, 24);
  put_le(out, e->test_faucet, 4); put_le(out + 4, e->directory_count, 4); put_le(out + 8, TICKS, 4);
  put_le(out + 12, ORDERS, 4); put_le(out + 16, ACCOUNTS, 4); put_le(out + 20, GROUP, 4); put_le(out + 24, SECTIONS, 4);
  put_le(out + 28, DIRECTORY, 4); sha_update(&h, out, 32);
  sha_update(&h, accounts, 32); sha_update(&h, sections, 32);
  sha_final(&h, out);
}
static __device__ __noinline__ void engine_worm_fold(const Engine* e, const uint8_t* head, uint8_t* out) {
  if (!e->worm_open) return;
  uint8_t formed[32], subroot[32];
  if (!head) { ::tc_worm::coreb::manifest_head(e->worm, formed); head = formed; }
#ifdef TC_BREAK_UW_SEAL_SUBROOT
  for (int i = 0; i < 32; ++i) subroot[i] = 0;
#else
  ::tc_worm::coreb::subroot(e->worm, ::tc_worm::coreb::Blobs{}, subroot);
#endif
  Sha256 h; sha_init(&h); sha_update(&h, ENGINE_WORM, 32); sha_update(&h, out, 32); sha_update(&h, head, 32);
  sha_update(&h, subroot, 32);
  sha_final(&h, out);
}
static __device__ __noinline__ void engine_seal(const Engine* e, const uint8_t* accounts, const uint8_t* sections,
                                                uint8_t* out, const uint8_t* head = nullptr) {
  engine_seal_rows(e, accounts, sections, out);
  engine_worm_fold(e, head, out);
}
#else
// The engine root from the accounts and sections roots (neither `out`): the label, the header, the sizes, the roots.
static __device__ __noinline__ void engine_seal(const Engine* e, const uint8_t* accounts, const uint8_t* sections,
                                                uint8_t* out) {
  Sha256 h; sha_init(&h); sha_update(&h, ENGINE_STATE, 32);
  put_le(out, e->executed, 8); put_le(out + 8, e->total_usdc, 8); put_le(out + 16, e->total_amba, 8);
  sha_update(&h, out, 24);
  put_le(out, e->test_faucet, 4); put_le(out + 4, e->directory_count, 4); put_le(out + 8, TICKS, 4);
  put_le(out + 12, ORDERS, 4); put_le(out + 16, ACCOUNTS, 4); put_le(out + 20, GROUP, 4); put_le(out + 24, SECTIONS, 4);
  put_le(out + 28, DIRECTORY, 4); sha_update(&h, out, 32);
  sha_update(&h, accounts, 32); sha_update(&h, sections, 32);
  sha_final(&h, out);
}
#endif
// One section's root with nothing kept: its leaves hashed in order and folded as they come (RETIRE's final root, and
// every live section of the full root).
static __device__ __noinline__ void section_root(const Engine* e, const Section* s, uint8_t* out) {
  uint8_t roots[3][32], leaf[32];
  merkle::Accumulator<PEAKS> fold;
  for (uint32_t side = 0; side < 2; ++side) {
    merkle::transcript_init(fold);
    for (uint32_t g = 0; g < LEVEL_GROUPS; ++g) { levels_leaf(s, side, g, leaf); merkle::transcript_append(fold, leaf); }
    merkle::transcript_tree(fold, roots[side]);
  }
  const Positions* p = positions_of(e, s);
  merkle::transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g) { positions_leaf(p, g, leaf); merkle::transcript_append(fold, leaf); }
  merkle::transcript_tree(fold, roots[2]);
  section_seal(s, roots[0], roots[1], roots[2], out);
}
// Directory entry i's leaf from the state alone: zero past the listed entries, else its section's root (live) or the
// final root the entry keeps (retired).
static __device__ __noinline__ void directory_leaf_full(const Engine* e, uint32_t i, uint8_t* out) {
  if (i >= e->directory_count) { for (int j = 0; j < 32; ++j) out[j] = 0; return; }
  const DirEntry& d = e->directory[i];
  uint8_t root[32];
#ifdef TC_BREAK_U_RETIRED_LIVE
  section_root(e, &e->sections[d.slot], root);  // Broken build: a retired entry binds what its old slot holds now.
#else
  if (d.state == DIR_RETIRED) merkle::copy32(root, d.root);
  else section_root(e, &e->sections[d.slot], root);
#endif
  directory_leaf(i, d, root, out);
}
// Every live section's book sound (tc/unified.cuh book_sound): the leaves walk the lists, so no root without it.
static __device__ __noinline__ bool books_sound(Engine* e) {
  for (uint32_t i = 0; i < SECTIONS; ++i)
    if (e->sections[i].market && !book_sound(e, i)) return false;
  return true;
}
// The two subtrees' roots an engine root binds (a proof's ends).
struct Parts {
  uint8_t accounts[32], sections[32];
};
// The engine root, the definition: every leaf hashed from the state and folded as it comes; reads the state and
// nothing else (the kept trees are checked against it). False, with `out` zero, when a live book is not sound.
static __device__ __noinline__ bool engine_root_full(Engine* e, uint8_t* out, Parts* parts = nullptr) {
  for (int i = 0; i < 32; ++i) out[i] = 0;
  if (!books_sound(e)) return false;
  uint8_t accounts[32], sections[32], leaf[32];
  merkle::Accumulator<PEAKS> fold;
  merkle::transcript_init(fold);
  for (uint32_t g = 0; g < ACCOUNT_GROUPS; ++g) { account_leaf(e, g, leaf); merkle::transcript_append(fold, leaf); }
  merkle::transcript_tree(fold, accounts);
  merkle::transcript_init(fold);
  for (uint32_t i = 0; i < DIRECTORY_LEAVES; ++i) { directory_leaf_full(e, i, leaf); merkle::transcript_append(fold, leaf); }
  merkle::transcript_tree(fold, sections);
  engine_seal(e, accounts, sections, out);
  if (parts) { merkle::copy32(parts->accounts, accounts); merkle::copy32(parts->sections, sections); }
  return true;
}

// ---- Kept trees -------------------------------------------------------------------------------------------------------
// Today's Tree<G> (nodes and dirty bits) for each tree, and each live slot's last section root. The rule every writer
// keeps (commitment/market.cuh Kept's): once built, every leaf not marked, and every slot root not stale, is that
// leaf's or that section's hash in the state the set names: the caller's version tag (format B's: two forks of one
// parent can have equal counts; null is 32 zero bytes) and the engine's `executed`. A set that does not describe the
// state is rebuilt whole by the next root: forgetting a mark costs correctness, which is why every root is checked
// against engine_root_full in the fuzz; not following costs time only. None of it is hashed or signed.
struct SectionKept {
  merkle::Tree<LEVEL_GROUPS> levels[2];
  uint8_t root[32];  // the section root as last computed
  uint32_t stale, pad;  // 1: something of the slot changed since `root`
};
struct Kept {
  merkle::Tree<ACCOUNT_GROUPS> accounts;
  merkle::Tree<DIRECTORY_LEAVES> directory;
  SectionKept sections[SECTIONS];
#if TC_UNIFIED_FUTURE_SLOTS
  merkle::Tree<ACCOUNT_GROUPS> futures[FUTURE_SLOTS];  // each futures slot's positions tree (contract 18)
#endif
  uint8_t tag[32];
  uint64_t executed;
  uint32_t named, pad;  // 1: (tag, executed) name the state the trees describe
};
TC_FN void kept_reset(Kept& k) {
  merkle::tree_reset(k.accounts);
  merkle::tree_reset(k.directory);
  for (uint32_t s = 0; s < SECTIONS; ++s) {
    merkle::tree_reset(k.sections[s].levels[0]);
    merkle::tree_reset(k.sections[s].levels[1]);
    k.sections[s].stale = 1;
  }
#if TC_UNIFIED_FUTURE_SLOTS
  for (uint32_t f = 0; f < FUTURE_SLOTS; ++f) merkle::tree_reset(k.futures[f]);
#endif
  k.named = 0;
}
TC_FN bool kept_follows(const Kept& k, const Engine* e, const uint8_t* tag) {
  if (!k.named || k.executed != e->executed) return false;
  uint8_t difference = 0;
  for (int i = 0; i < 32; ++i) difference |= k.tag[i] ^ (tag ? tag[i] : 0);
  return difference == 0;
}
TC_FN void kept_name(Kept& k, const Engine* e, const uint8_t* tag) {
  for (int i = 0; i < 32; ++i) k.tag[i] = tag ? tag[i] : 0;
  k.executed = e->executed;
  k.named = 1;
}
// The leaves a Touched names (tc/unified.cuh): 16 bits of a word to a leaf.
template<uint32_t G>
TC_FN void mark_words(merkle::Tree<G>& tree, const uint64_t* words, uint32_t count) {
  for (uint32_t w = 0; w < count; ++w)
    if (words[w])
      for (uint32_t j = 0; j < 64 / GROUP; ++j)
        if ((words[w] >> (j * GROUP)) & 0xFFFFu) merkle::tree_mark(tree, w * (64 / GROUP) + j);
}
static_assert(64 % GROUP == 0, "a leaf's bits lie within one word of Touched");
// What events wrote, as marks: rows to account leaves; a slot's positions and levels to its leaves; any mark of a slot
// (every event naming a section marks its header, tc/unified.cuh) makes its root stale and marks every directory leaf
// whose entry occupies or occupied the slot (the entry listed into it, the one retired from it); `whole` rebuilds the
// slot's trees. `e` is the state after the events.
// The rows' marks into the accounts tree by many workers: a worker a word of the tree's dirty bits (the 16 words of rows
// whose leaves it holds), so no two share a word (the sink's root, auth::unified_root_grid); mark_words' bits.
TC_FN void kept_mark_rows(Kept& k, const Touched& t, uint32_t rank, uint32_t size) {
  constexpr uint32_t LEAVES_A_WORD = 64 / GROUP, ROW_WORDS = 64 / LEAVES_A_WORD;
  for (uint32_t d = rank; d < (ACCOUNT_GROUPS + 63) / 64; d += size) {
    uint64_t bits = 0;
    for (uint32_t w = d * ROW_WORDS; w < (d + 1) * ROW_WORDS && w < ACCOUNTS / 64; ++w)
      if (t.rows[w])
        for (uint32_t j = 0; j < LEAVES_A_WORD; ++j)
          if ((t.rows[w] >> (j * GROUP)) & 0xFFFFu) bits |= uint64_t(1) << ((w * LEAVES_A_WORD + j) % 64);
    if (bits) k.accounts.dirty[d] |= bits;
  }
}
// kept_mark's other marks (the slots' and the directory's): one worker.
TC_FN void kept_mark_sections(Kept& k, const Engine* e, const Touched& t);
TC_FN void kept_mark(Kept& k, const Engine* e, const Touched& t) {
  kept_mark_rows(k, t, 0, 1);
  kept_mark_sections(k, e, t);
}
TC_FN void kept_mark_sections(Kept& k, const Engine* e, const Touched& t) {
  const uint64_t slots = t.sections | t.whole;
  for (uint32_t s = 0; s < SECTIONS; ++s) {
    if (!((slots >> s) & 1)) continue;
    SectionKept& sk = k.sections[s];
    sk.stale = 1;
#if TC_UNIFIED_FUTURE_SLOTS
    // The slot's positions are its futures slot's as the events left it (a LIST or RETIRE that changes which one is
    // `whole`: a futures slot is taken only by a LIST, so a tree another section left behind is reset before use).
    const uint32_t f = e->sections[s].future;
#endif
    if ((t.whole >> s) & 1) {
      merkle::tree_reset(sk.levels[0]); merkle::tree_reset(sk.levels[1]);
#if TC_UNIFIED_FUTURE_SLOTS
      if (f < FUTURE_SLOTS) merkle::tree_reset(k.futures[f]);
#endif
    } else {
#if TC_UNIFIED_FUTURE_SLOTS
      if (f < FUTURE_SLOTS) mark_words(k.futures[f], t.positions[s], ACCOUNTS / 64);
#endif
      mark_words(sk.levels[0], t.levels[s][0], TICKS / 64);
      mark_words(sk.levels[1], t.levels[s][1], TICKS / 64);
    }
    for (uint32_t i = 0; i < e->directory_count; ++i)
      if (e->directory[i].slot == s) merkle::tree_mark(k.directory, i);
  }
}
struct AccountLeafOf {
  const Engine* e;
  TC_FN void operator()(uint32_t g, uint8_t* out) const { account_leaf(e, g, out); }
};
struct LevelsLeafOf {
  const Section* s; uint32_t side;
  TC_FN void operator()(uint32_t g, uint8_t* out) const { levels_leaf(s, side, g, out); }
};
struct PositionsLeafOf {
  const Positions* p;
  TC_FN void operator()(uint32_t g, uint8_t* out) const { positions_leaf(p, g, out); }
};
struct DirectoryLeafOf {
  const Engine* e; const Kept* k;
  TC_FN void operator()(uint32_t i, uint8_t* out) const {
    if (i >= e->directory_count) { for (int j = 0; j < 32; ++j) out[j] = 0; return; }
    const DirEntry& d = e->directory[i];
#ifdef TC_BREAK_U_RETIRED_LIVE
    directory_leaf(i, d, k->sections[d.slot].root, out);  // Broken build: a retired entry binds its old slot's root.
#else
    directory_leaf(i, d, d.state == DIR_RETIRED ? d.root : k->sections[d.slot].root, out);
#endif
  }
};
// The engine root from kept trees: only marked leaves and their ancestors, and stale sections, are hashed; a set that
// does not describe this state is rebuilt from it whole. Its bytes are engine_root_full's. False (the set left as it
// was, `out` zero) when a live book is not sound. The set then describes this state, named (tag, executed).
static __device__ __noinline__ bool engine_root_kept(Engine* e, Kept& k, uint8_t* out, Parts* parts = nullptr,
                                                    const uint8_t* tag = nullptr) {
  for (int i = 0; i < 32; ++i) out[i] = 0;
  if (!books_sound(e)) return false;
  if (!kept_follows(k, e, tag)) kept_reset(k);
  merkle::tree_refresh(k.accounts, AccountLeafOf{e});
  for (uint32_t s = 0; s < SECTIONS; ++s) {
    const Section* sec = &e->sections[s];
    SectionKept& sk = k.sections[s];
    if (!sec->market || !sk.stale) continue;
    merkle::tree_refresh(sk.levels[0], LevelsLeafOf{sec, 0});
    merkle::tree_refresh(sk.levels[1], LevelsLeafOf{sec, 1});
    const uint8_t* positions = zero_positions_root();
#if TC_UNIFIED_FUTURE_SLOTS
    if (sec->future < FUTURE_SLOTS) {
      merkle::tree_refresh(k.futures[sec->future], PositionsLeafOf{&e->positions[sec->future]});
      positions = merkle::tree_root(k.futures[sec->future]);
    }
#endif
    section_seal(sec, merkle::tree_root(sk.levels[0]), merkle::tree_root(sk.levels[1]), positions, sk.root);
    sk.stale = 0;
  }
  merkle::tree_refresh(k.directory, DirectoryLeafOf{e, &k});
  engine_seal(e, merkle::tree_root(k.accounts), merkle::tree_root(k.directory), out);
  if (parts) {
    merkle::copy32(parts->accounts, merkle::tree_root(k.accounts));
    merkle::copy32(parts->sections, merkle::tree_root(k.directory));
  }
  kept_name(k, e, tag);
  return true;
}
// A Touched to zero (a scratch in global memory: at production sizes it is far past a thread's stack). Only the slots
// marked dirty hold position or level marks (tc/unified.cuh mark_position, mark_level), so only they are cleared; a
// Touched must start all zero (Engine init, or this) for that to hold.
TC_FN void touched_clear(Touched* t) {
  for (uint32_t w = 0; w < ACCOUNTS / 64; ++w) t->rows[w] = 0;
  const uint64_t dirty = t->sections | t->whole;
  t->sections = t->whole = 0;
  for (uint32_t s = 0; s < SECTIONS; ++s) {
    if (!((dirty >> s) & 1)) continue;
#if TC_UNIFIED_FUTURE_SLOTS
    for (uint32_t w = 0; w < ACCOUNTS / 64; ++w) t->positions[s][w] = 0;
#endif
    for (uint32_t w = 0; w < TICKS / 64; ++w) t->levels[s][0][w] = t->levels[s][1][w] = 0;
  }
}
// One event by the engine's rules, with the kept trees following it (commitment/market.cuh apply_event_kept's rule):
// the rules are tc/unified.cuh's and are given no say here; the trees learn what the event wrote and that they now
// describe the state after it. Trees that did not describe the state before it are left alone, and still do not.
// `scratch`: a Touched in global memory.
static __device__ __noinline__ void apply_request_kept(Engine* e, Kept* k, Touched* scratch, const TxVector* tx,
                                                       Outcome* out, const uint8_t* request = nullptr,
                                                       const uint8_t* tag = nullptr, bool leaf = true) {
  if (!k || !kept_follows(*k, e, tag)) { apply_request(e, tx, out, request, nullptr, leaf); return; }
  touched_clear(scratch);
  apply_request(e, tx, out, request, scratch, leaf);
  kept_mark(*k, e, *scratch);
  kept_name(*k, e, tag);
}
static __device__ __noinline__ void apply_import_kept(Engine* e, Kept* k, Touched* scratch, const TxVector* tx,
                                                      Outcome* out, const uint8_t* request = nullptr,
                                                      const uint8_t* tag = nullptr) {
  if (!k || !kept_follows(*k, e, tag)) { apply_import(e, tx, out, request, nullptr); return; }
  touched_clear(scratch);
  apply_import(e, tx, out, request, scratch);
  kept_mark(*k, e, *scratch);
  kept_name(*k, e, tag);
}
static __device__ __noinline__ void place_kept(Engine* e, Kept* k, Touched* scratch, const TxVector* tx, Outcome* out,
                                               const uint8_t* tag = nullptr) {
  if (!k || !kept_follows(*k, e, tag)) { place(e, tx, out, nullptr); return; }
  touched_clear(scratch);
  place(e, tx, out, scratch);
  kept_mark(*k, e, *scratch);
  kept_name(*k, e, tag);
}

// ---- Proofs -----------------------------------------------------------------------------------------------------------
// The audit path of leaf `index` in a built perfect tree, leaf to root (RFC 6962 2.1.1 for a power-of-two count):
// log2(G) sibling hashes.
template<uint32_t G>
TC_FN uint32_t tree_path(const merkle::Tree<G>& t, uint32_t index, uint8_t (*path)[32]) {
  uint32_t n = 0;
  for (uint32_t node = G + index; node > 1; node >>= 1, ++n) {
#ifdef TC_BREAK_U_PATH_SIBLING
    merkle::copy32(path[n], t.nodes[n ? node ^ 1 : node]);  // Broken build: the first step's "sibling" is the leaf.
#else
    merkle::copy32(path[n], t.nodes[node ^ 1]);
#endif
  }
  return n;
}
// A row's proof: its leaf's group and that leaf's path in the accounts tree.
struct RowProof {
  uint32_t account, group, count, pad;
  uint8_t path[ACCOUNT_DEPTH][32];
};
// A position's proof: the section's directory entry and its path in the sections tree, the section's three roots (its
// header is the state's), and the account's group's path in the positions tree.
struct PositionProof {
  uint32_t entry, account, sections_count, positions_count;
  uint8_t sections_path[DIRECTORY_DEPTH][32];
  uint8_t bids[32], asks[32], positions[32];
  uint8_t positions_path[ACCOUNT_DEPTH][32];
};
// From kept trees engine_root_kept has just left describing `e`.
TC_FN void row_proof(const Kept& k, uint32_t account, RowProof& p) {
  p.account = account; p.group = account / GROUP; p.pad = 0;
  p.count = tree_path(k.accounts, p.group, p.path);
}
// False for an entry that is not live or an account off the rows. A spot section keeps no positions tree: its path is
// the all-zero tree's, built in `zero` (the caller's scratch; null: no proof of a spot section's position).
TC_FN bool position_proof(const Engine* e, const Kept& k, uint32_t entry, uint32_t account, PositionProof& p,
                          merkle::Tree<ACCOUNT_GROUPS>* zero = nullptr) {
  if (entry >= e->directory_count || e->directory[entry].state != DIR_LIVE || account >= ACCOUNTS) return false;
  const Section* s = &e->sections[e->directory[entry].slot];
  const SectionKept& sk = k.sections[e->directory[entry].slot];
  const merkle::Tree<ACCOUNT_GROUPS>* positions = zero;
#if TC_UNIFIED_FUTURE_SLOTS
  if (s->future < FUTURE_SLOTS) positions = &k.futures[s->future];
  else
#endif
  if (zero) {
    merkle::tree_reset(*zero);
    merkle::tree_refresh(*zero, PositionsLeafOf{nullptr});
  }
  (void)s;
  if (!positions) return false;
  p.entry = entry; p.account = account;
  p.sections_count = tree_path(k.directory, entry, p.sections_path);
  merkle::copy32(p.bids, merkle::tree_root(sk.levels[0]));
  merkle::copy32(p.asks, merkle::tree_root(sk.levels[1]));
  merkle::copy32(p.positions, merkle::tree_root(*positions));
  p.positions_count = tree_path(*positions, account / GROUP, p.positions_path);
  return true;
}
// The checks a holder of the state's leaves runs: the row's leaf up its path to `accounts`; the position's leaf up to
// the positions root, the section's root from its header and three roots, its directory leaf up to `sections`. With
// engine_seal over the two, the engine root.
static __device__ __noinline__ bool verify_row(const Engine* e, const RowProof& p, const uint8_t* accounts) {
  uint8_t leaf[32];
  if (p.account >= ACCOUNTS || p.group != p.account / GROUP) return false;
  account_leaf(e, p.group, leaf);
  return merkle::verify_inclusion(leaf, p.group, ACCOUNT_GROUPS, p.path, p.count, accounts);
}
static __device__ __noinline__ bool verify_position(const Engine* e, const PositionProof& p, const uint8_t* sections) {
  uint8_t leaf[32], root[32];
  if (p.entry >= e->directory_count || p.account >= ACCOUNTS) return false;
  const DirEntry& d = e->directory[p.entry];
  if (d.state != DIR_LIVE) return false;
  const Section* s = &e->sections[d.slot];
  positions_leaf(positions_of(e, s), p.account / GROUP, leaf);
  if (!merkle::verify_inclusion(leaf, p.account / GROUP, ACCOUNT_GROUPS, p.positions_path, p.positions_count,
                                p.positions))
    return false;
  section_seal(s, p.bids, p.asks, p.positions, root);
  directory_leaf(p.entry, d, root, leaf);
  return merkle::verify_inclusion(leaf, p.entry, DIRECTORY_LEAVES, p.sections_path, p.sections_count, sections);
}

// ---- The engine root by many workers (the sink's state root: protocol/core_b_exec/state_root.cuh) ----------------------
// engine_root_kept's 32 bytes and its kept set, by `size` workers in a fixed sequence of ROOT_STEPS steps with a barrier
// after each (root_step(.., step, rank, size, ..) for step 0, 1, ...): every live section's book checked (book_sound's
// boolean, by pointer jumping as parallel/book_check.cuh checks a MarketState's), then the kept trees refreshed the way
// commitment/market.cuh refresh_market_forest refreshes a market's (every marked leaf of every tree in one step, then
// one layer of every tree a step), the stale sections sealed, the directory's leaves and layers, the engine seal.
// Determinism: in a step a worker writes only what its rank owns (item i of a step's list goes to rank i % size) or adds
// into a counter (an atomic: the total does not depend on the order), and reads only what earlier steps wrote; a word
// two workers may write (pred, owner) is one whose book the check refuses whatever the order. So the bytes do not depend
// on the number of workers or the order they run in: a host build runs one worker (engine_root_steps), the harness's
// host test several in shuffled orders (tests/unified_engine.cu TC_UNI_ROOT_WORKERS), the card a grid.
// The tree helpers are written here (the ordering copy's tree.cuh has no grid helpers; the sink's grid_tree_leaves and
// grid_tree_layer exist only under TC_CB_DISJOINT_ROOT_FORESTS or TC_AUTH_MERKLE_AUTHORITY) and keep grid_tree_layer's
// rule: a node is rehashed when the tree was never built or a marked leaf lies under it, which is tree_refresh's set.
// Broken build (traffic/unified_fuzz.py --mutants): TC_BREAK_U_GRID_LAYER.
constexpr uint32_t BOOK_LISTS = 2 * TICKS + 1;     // list L < 2 TICKS: levels[L / TICKS][L % TICKS]; 2 TICKS: the free list
constexpr uint32_t BOOK_FROM_HEAD = 0x80000000u;   // pred: pointed to by list L's head (BOOK_FROM_HEAD | L)
constexpr uint32_t BOOK_DONE = 0x80000000u;        // jump: the list's end is known (BOOK_DONE | end)
constexpr uint32_t BOOK_ROUNDS = log2_of(pow2_at_least(ORDERS));  // a slot is at most ORDERS - 1 links from its end
static_assert(ORDERS <= (1u << BOOK_ROUNDS) && ORDERS < BOOK_DONE && BOOK_LISTS < BOOK_FROM_HEAD,
              "the rounds cover the longest list; a slot and a list fit beside the flags");
constexpr uint32_t LEVEL_DEPTH = log2_of(LEVEL_GROUPS);
constexpr uint32_t TREE_DEPTH = ACCOUNT_DEPTH > LEVEL_DEPTH ? ACCOUNT_DEPTH : LEVEL_DEPTH;
// The steps, in order.
constexpr uint32_t STEP_BOOK_CLEAR = 0, STEP_BOOK_EDGES = 1, STEP_BOOK_ROUND = 2,
                   STEP_BOOK_ENDS = STEP_BOOK_ROUND + BOOK_ROUNDS, STEP_BOOK_LOCAL = STEP_BOOK_ENDS + 1,
                   STEP_DECIDE = STEP_BOOK_LOCAL + 1, STEP_PRICES = STEP_DECIDE + 1, STEP_LEAVES = STEP_PRICES + 1,
                   STEP_LAYER = STEP_LEAVES + 1,
                   STEP_SEAL = STEP_LAYER + TREE_DEPTH, STEP_DIRECTORY_LEAVES = STEP_SEAL + 1,
#if TC_UNIFIED_WORM_VM
                   // STEP_WORM: the bank's manifest head in chunks, one worker a chunk (engine_seal's fold).
                   STEP_DIRECTORY_LAYER = STEP_DIRECTORY_LEAVES + 1, STEP_WORM = STEP_DIRECTORY_LAYER + DIRECTORY_DEPTH,
                   STEP_FINISH = STEP_WORM + 1, ROOT_STEPS = STEP_FINISH + 1;
#else
                   STEP_DIRECTORY_LAYER = STEP_DIRECTORY_LEAVES + 1, STEP_FINISH = STEP_DIRECTORY_LAYER + DIRECTORY_DEPTH,
                   ROOT_STEPS = STEP_FINISH + 1;
#endif
// One live slot's book check (job scratch, never hashed; its contents never change the result).
struct BookWork {
  uint32_t indeg[ORDERS], pred[ORDERS], jump[2][ORDERS], owner[ORDERS];
  uint32_t fail, live, bid, ask;  // bid: the highest non-empty bid price + 1 (0: none); ask: the lowest (NIL: none)
};
#if TC_CHUNKED_LEVELS
// u2: a price's level as its leaf binds it (its count and queue root), one worker a price (STEP_PRICES), so a level
// leaf's 16 queues are walked and hashed side by side; the leaf then hashes the 16 (STEP_LEAVES).
struct PriceQueue {
  uint32_t count;
  uint8_t root[32];
};
#endif
// The root's scratch (global memory: one a process in the sink, the harness's own on the host).
struct RootWork {
  BookWork book[SECTIONS];
#if TC_CHUNKED_LEVELS
  PriceQueue queue[SECTIONS][2][TICKS];
#endif
  uint32_t state;    // after STEP_DECIDE: 1 every live book sound (the trees refresh), 2 a book refused (no root)
  uint32_t refresh;  // after STEP_DECIDE: bit s, slot s is live and stale (its trees refresh, its root is sealed)
  uint32_t ok;       // after STEP_FINISH: 1 the root is in `out`
  uint32_t valid;    // the caller's (auth::unified_root_grid): 1 the state's own checks passed, every lane reads it
  uint32_t marking;  // the caller's: 1 the run's marks go into the trees (kept_mark_rows by every lane)
#if TC_UNIFIED_WORM_VM
  // STEP_WORM: the bank's manifest (its length and chunk count, every worker computes them alike) and each chunk's
  // digest, worker k % size hashing chunk k (coreb manifest_chunk); STEP_FINISH forms the head from them.
  uint64_t worm_length;
  uint32_t worm_chunks, worm_pad;
  uint8_t worm_digest[::tc_worm::coreb::MANIFEST_CHUNKS_MAX][32];
#endif
};
static_assert(SECTIONS <= 32, "a slot a bit of RootWork.refresh");
TC_FN void root_fail(uint32_t* flag) {
#ifdef __CUDA_ARCH__
  atomicOr(flag, 1u);
#else
  *flag = 1;
#endif
}
TC_FN void root_add(uint32_t* to, uint32_t v) {
#ifdef __CUDA_ARCH__
  atomicAdd(to, v);
#else
  *to += v;
#endif
}
TC_FN void root_max(uint32_t* to, uint32_t v) {
#ifdef __CUDA_ARCH__
  atomicMax(to, v);
#else
  if (v > *to) *to = v;
#endif
}
TC_FN void root_min(uint32_t* to, uint32_t v) {
#ifdef __CUDA_ARCH__
  atomicMin(to, v);
#else
  if (v < *to) *to = v;
#endif
}
TC_FN uint32_t book_head(const Section* s, uint32_t list) {
  return list < 2 * TICKS ? s->levels[list / TICKS][list % TICKS].head : s->free_head;
}
#if TC_CHUNKED_LEVELS
// levels_leaf's bytes from the queues STEP_PRICES left (u2).
struct LevelsLeafOfQueues {
  const PriceQueue* q; uint32_t side;  // q: the side's TICKS queues
  TC_FN void operator()(uint32_t g, uint8_t* out) const {
    Sha256 h; sha_init(&h); sha_update(&h, LEVELS_LEAF_V3, 32);
    put_le(out, side, 4); put_le(out + 4, g, 4); sha_update(&h, out, 8);
    for (uint32_t price = g * GROUP; price < (g + 1) * GROUP; ++price) {
      put_le(out, q[price].count, 4); sha_update(&h, out, 4);
      sha_update(&h, q[price].root, 32);
    }
    sha_final(&h, out);
  }
};
#endif
// Whether leaves first .. first + span - 1 hold a mark (a tree never built: every leaf is to be hashed).
template<uint32_t G>
TC_FN bool span_marked(const merkle::Tree<G>& t, uint32_t first, uint32_t span) {
  if (!t.built) return true;
  if (span < 64) return ((t.dirty[first / 64] >> (first % 64)) & (~uint64_t(0) >> (64 - span))) != 0;
  for (uint32_t w = first / 64; w < (first + span) / 64; ++w)
    if (t.dirty[w]) return true;
  return false;
}
template<uint32_t G, typename Leaf>
TC_FN void grid_leaves(merkle::Tree<G>& t, const Leaf& leaf, uint32_t rank, uint32_t size) {
  for (uint32_t i = rank; i < G; i += size)
    if (span_marked(t, i, 1)) leaf(i, t.nodes[G + i]);
}
// Layer `layer` of a tree (0: the leaves' parents): its nodes with a mark under them, from the layer below.
template<uint32_t G>
TC_FN void grid_layer(merkle::Tree<G>& t, uint32_t layer, uint32_t rank, uint32_t size) {
  if (layer >= 31 || !(G >> (layer + 1))) return;
  const uint32_t width = G >> (layer + 1), span = G / width;
  for (uint32_t i = rank; i < width; i += size) {
#ifdef TC_BREAK_U_GRID_LAYER
    if (!span_marked(t, i * span, span / 2)) continue;  // Broken build: a node sees only its left child's leaves.
#else
    if (!span_marked(t, i * span, span)) continue;
#endif
    const uint32_t node = width + i;
    merkle::node_hash(t.nodes[2 * node], t.nodes[2 * node + 1], t.nodes[node]);
  }
}
// A refreshed tree: no marks, built (tree_refresh's end).
template<uint32_t G>
TC_FN void grid_clean(merkle::Tree<G>& t, uint32_t rank, uint32_t size) {
  for (uint32_t w = rank; w < (G + 63) / 64; w += size) t.dirty[w] = 0;
  if (!rank) t.built = 1;
}
// One step of the root: every worker calls it with the same step, a barrier between steps. `tag` names the state as
// engine_root_kept's does; `out` the root, written by rank 0 (32 zero bytes from STEP_DECIDE; the root at STEP_FINISH).
static __device__ __noinline__ void root_step(Engine* e, Kept& k, RootWork& w, uint32_t step, uint32_t rank,
                                              uint32_t size, const uint8_t* tag, uint8_t* out, Parts* parts = nullptr) {
  if (step < STEP_DECIDE) {
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      const Section* s = &e->sections[slot];
      if (!s->market) continue;
      BookWork& b = w.book[slot];
      if (step == STEP_BOOK_CLEAR) {
        for (uint32_t o = rank; o < ORDERS; o += size) { b.indeg[o] = 0; b.owner[o] = NIL; }
        if (!rank) { b.fail = 0; b.live = 0; b.bid = 0; b.ask = NIL; }
      } else if (step == STEP_BOOK_EDGES) {
        // Every edge into a slot (its in-degree and predecessor), the links' bounds, the best levels.
        for (uint32_t o = rank; o < ORDERS; o += size) {
          const uint32_t x = s->orders[o].next;
          if (x == NIL) b.jump[0][o] = BOOK_DONE | o;
          else if (x >= ORDERS) { root_fail(&b.fail); b.jump[0][o] = BOOK_DONE | o; }
          else { root_add(&b.indeg[x], 1); b.pred[x] = o; b.jump[0][o] = x; }
        }
        for (uint32_t list = rank; list < BOOK_LISTS; list += size) {
          const uint32_t h = book_head(s, list);
          if (h == NIL) continue;
          if (h >= ORDERS) { root_fail(&b.fail); continue; }
          root_add(&b.indeg[h], 1); b.pred[h] = BOOK_FROM_HEAD | list;
          if (list < 2 * TICKS) {
            if (list / TICKS == BID) root_max(&b.bid, list % TICKS + 1);
            else root_min(&b.ask, list % TICKS);
          }
        }
      } else if (step < STEP_BOOK_ENDS) {
        // Each slot entered exactly once; the pointer jumping's rounds (each slot learns its list's end).
        const uint32_t round = step - STEP_BOOK_ROUND;
        const uint32_t* from = b.jump[round & 1];
        uint32_t* to = b.jump[(round + 1) & 1];
        for (uint32_t o = rank; o < ORDERS; o += size) {
          if (!round && b.indeg[o] != 1) root_fail(&b.fail);
          const uint32_t v = from[o];
          to[o] = (v & BOOK_DONE) ? v : from[v];
        }
      } else if (step == STEP_BOOK_ENDS) {
        // No cycle; each list's end named by its head; each level's tail its list's last slot.
        const uint32_t* end = b.jump[BOOK_ROUNDS & 1];
        for (uint32_t o = rank; o < ORDERS; o += size)
          if (!(end[o] & BOOK_DONE)) root_fail(&b.fail);
        for (uint32_t list = rank; list < BOOK_LISTS; list += size) {
          const uint32_t h = book_head(s, list);
          uint32_t last = NIL;
          if (h != NIL) {
            if (h >= ORDERS || !(end[h] & BOOK_DONE)) { root_fail(&b.fail); continue; }
            last = end[h] & ~BOOK_DONE;
            b.owner[last] = list;
          }
          if (list < 2 * TICKS && s->levels[list / TICKS][list % TICKS].tail != last) root_fail(&b.fail);
        }
      } else {
        // STEP_BOOK_LOCAL: each order on a level's list: its prev, account, remaining and position (book_sound's).
        const uint32_t* end = b.jump[BOOK_ROUNDS & 1];
        uint32_t live = 0;
        for (uint32_t o = rank; o < ORDERS; o += size) {
          const uint32_t v = end[o];
          if (!(v & BOOK_DONE)) continue;
          const uint32_t list = b.owner[v & ~BOOK_DONE];
          if (list == NIL) { root_fail(&b.fail); continue; }
          if (list == 2 * TICKS) continue;
          ++live;
          const Order& order = s->orders[o];
          const uint32_t p = b.pred[o];
          const bool first = p & BOOK_FROM_HEAD;
          if (!first && p >= ORDERS) { root_fail(&b.fail); continue; }
          const uint64_t before = first ? 0 : s->orders[p].position;
          if (order.prev != (first ? NIL : p) || order.account >= ACCOUNTS || !order.remaining ||
              order.position <= before || order.position > s->executed)
            root_fail(&b.fail);
        }
        if (live) root_add(&b.live, live);
      }
    }
    return;
  }
  if (step == STEP_DECIDE) {
    if (rank) return;
    bool sound = true;
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      const Section* s = &e->sections[slot];
      if (!s->market) continue;
      const BookWork& b = w.book[slot];
      const uint32_t bid = b.bid ? b.bid - 1 : NIL;
      sound = sound && !b.fail && b.live == s->live && bid == s->best_bid && b.ask == s->best_ask &&
              (bid == NIL || b.ask == NIL || bid < b.ask);
    }
    w.ok = 0;
    for (int i = 0; i < 32; ++i) out[i] = 0;
    if (!sound) { w.state = 2; return; }  // no root; the set as it was
    w.state = 1;
    if (!kept_follows(k, e, tag)) kept_reset(k);
    w.refresh = 0;
    for (uint32_t slot = 0; slot < SECTIONS; ++slot)
      if (e->sections[slot].market && k.sections[slot].stale) w.refresh |= 1u << slot;
    (void)zero_positions_root();  // hashed once a process, here, before any seal reads it
    return;
  }
  if (w.state != 1) return;
  if (step == STEP_PRICES) {
#if TC_CHUNKED_LEVELS
    // Each price of a marked level leaf (every price of a tree not built): its count and queue root.
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      if (!((w.refresh >> slot) & 1)) continue;
      const Section* s = &e->sections[slot];
      for (uint32_t i = rank; i < 2 * TICKS; i += size) {
        const uint32_t side = i / TICKS, price = i % TICKS;
        if (!span_marked(k.sections[slot].levels[side], price / GROUP, 1)) continue;
        PriceQueue& q = w.queue[slot][side][price];
        q.count = level_count(s, side, price);
        queue_root_v3(s, side, price, q.count, q.root);
      }
    }
#endif
  } else if (step == STEP_LEAVES) {
    grid_leaves(k.accounts, AccountLeafOf{e}, rank, size);
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      if (!((w.refresh >> slot) & 1)) continue;
      const Section* s = &e->sections[slot];
#if TC_CHUNKED_LEVELS
      grid_leaves(k.sections[slot].levels[0], LevelsLeafOfQueues{w.queue[slot][0], 0}, rank, size);
      grid_leaves(k.sections[slot].levels[1], LevelsLeafOfQueues{w.queue[slot][1], 1}, rank, size);
#else
      grid_leaves(k.sections[slot].levels[0], LevelsLeafOf{s, 0}, rank, size);
      grid_leaves(k.sections[slot].levels[1], LevelsLeafOf{s, 1}, rank, size);
#endif
#if TC_UNIFIED_FUTURE_SLOTS
      if (s->future < FUTURE_SLOTS)
        grid_leaves(k.futures[s->future], PositionsLeafOf{&e->positions[s->future]}, rank, size);
#endif
    }
  } else if (step < STEP_SEAL) {
    const uint32_t layer = step - STEP_LAYER;
    grid_layer(k.accounts, layer, rank, size);
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      if (!((w.refresh >> slot) & 1)) continue;
      grid_layer(k.sections[slot].levels[0], layer, rank, size);
      grid_layer(k.sections[slot].levels[1], layer, rank, size);
#if TC_UNIFIED_FUTURE_SLOTS
      const uint32_t f = e->sections[slot].future;
      if (f < FUTURE_SLOTS) grid_layer(k.futures[f], layer, rank, size);
#endif
    }
  } else if (step == STEP_SEAL) {
    // Every tree below the directory is refreshed: its marks cleared, each stale slot's root sealed (one worker a slot),
    // as engine_root_kept leaves them.
    grid_clean(k.accounts, rank, size);
    for (uint32_t slot = 0; slot < SECTIONS; ++slot) {
      if (!((w.refresh >> slot) & 1)) continue;
      SectionKept& sk = k.sections[slot];
      const Section* s = &e->sections[slot];
      grid_clean(sk.levels[0], rank, size);
      grid_clean(sk.levels[1], rank, size);
      const uint8_t* positions = zero_positions_bytes;
#if TC_UNIFIED_FUTURE_SLOTS
      if (s->future < FUTURE_SLOTS) {
        grid_clean(k.futures[s->future], rank, size);
        positions = merkle::tree_root(k.futures[s->future]);
      }
#endif
      if (slot % size == rank) {
        section_seal(s, merkle::tree_root(sk.levels[0]), merkle::tree_root(sk.levels[1]), positions, sk.root);
        sk.stale = 0;
      }
    }
  } else if (step == STEP_DIRECTORY_LEAVES) {
    grid_leaves(k.directory, DirectoryLeafOf{e, &k}, rank, size);
#if TC_UNIFIED_WORM_VM
  } else if (step < STEP_WORM) {
    grid_layer(k.directory, step - STEP_DIRECTORY_LAYER, rank, size);
  } else if (step == STEP_WORM) {
    if (!e->worm_open) return;
    const uint64_t length = ::tc_worm::coreb::manifest_length(e->worm);
    const uint32_t chunks = ::tc_worm::coreb::manifest_chunks(length);
    if (!rank) { w.worm_length = length; w.worm_chunks = chunks; w.worm_pad = 0; }
    for (uint32_t c = rank; c < chunks && c < ::tc_worm::coreb::MANIFEST_CHUNKS_MAX; c += size)
      ::tc_worm::coreb::manifest_chunk(e->worm, nullptr, false, c, w.worm_digest[c]);
  } else {
    grid_clean(k.directory, rank, size);
    if (rank) return;
    uint8_t head[32];
    const bool chunked = e->worm_open && w.worm_chunks && w.worm_chunks <= ::tc_worm::coreb::MANIFEST_CHUNKS_MAX;
    if (chunked) ::tc_worm::coreb::manifest_head_of_chunks(w.worm_digest, w.worm_chunks, w.worm_length, head);
    engine_seal(e, merkle::tree_root(k.accounts), merkle::tree_root(k.directory), out, chunked ? head : nullptr);
#else
  } else if (step < STEP_FINISH) {
    grid_layer(k.directory, step - STEP_DIRECTORY_LAYER, rank, size);
  } else {
    grid_clean(k.directory, rank, size);
    if (rank) return;
    engine_seal(e, merkle::tree_root(k.accounts), merkle::tree_root(k.directory), out);
#endif
    if (parts) {
      merkle::copy32(parts->accounts, merkle::tree_root(k.accounts));
      merkle::copy32(parts->sections, merkle::tree_root(k.directory));
    }
    kept_name(k, e, tag);
    w.ok = 1;
  }
}
// The same root by one worker, every step in turn (the host harness; any caller with a RootWork and one thread).
static __device__ __noinline__ bool engine_root_steps(Engine* e, Kept& k, RootWork& w, uint8_t* out,
                                                      Parts* parts = nullptr, const uint8_t* tag = nullptr) {
  for (uint32_t step = 0; step < ROOT_STEPS; ++step) root_step(e, k, w, step, 0, 1, tag, out, parts);
  return w.state == 1 && w.ok;
}
}  // namespace tc::uni
