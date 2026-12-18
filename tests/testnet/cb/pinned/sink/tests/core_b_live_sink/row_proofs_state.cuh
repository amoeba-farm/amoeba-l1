// Part of core_b_live_sink.cu, included only from there, in order
// (inside its anonymous namespace, under TC_CB_TERM_EXTERNAL_API and TC_CB_ROW_PROOFS).
// Holds: the row proofs' device state and their audit-path and multi-proof helpers.

// Row proofs (core_b_row_proofs.cuh; docs/receipts.md): after range `index` executed,
// each applied row's receipt leaf preimage (its fills, arrival number and ring slot) and what places it under the
// range's receipt root, encoded as the client's datagrams, for the ordering module to send: batched (TC/api-proof/v2,
// one client's rows of a window a datagram, with one multi-proof), or, for a row too big for that, TC/api-proof/v1
// parts with its own audit path. Nothing is sent that does not check here: every leaf is rebuilt from the engine's
// event leaves and the tree's root must be the range's receipt root (else no proofs for the range); each row's event
// leaf must be what its request id, its fills and the head its reply row carries hash to (else that row goes
// without proof). Keyless: hashes only.
namespace rp=tc::consensus::coreb::row_proofs;
namespace rf=tc::consensus::coreb::row_fills;
__device__ rp::Board* proof_board;
__device__ uint32_t row_tamper_from=UINT32_MAX;  // TEST ONLY (tc_live_sink_row_tamper)
__device__ uint8_t proof_leaves[api::RECORDS][32], proof_nodes[api::RECORDS][32];
__device__ uint32_t proof_parts[api::RECORDS], proof_bytes[api::RECORDS], proof_part_base[api::RECORDS],
    proof_byte_base[api::RECORDS], proof_depth[api::RECORDS], proof_leaf[api::RECORDS], proof_next[api::RECORDS],
    proof_fills[api::RECORDS];
__device__ uint16_t proof_batch_nodes[api::RECORDS];
__device__ uint8_t proof_kind[api::RECORDS], proof_applied[api::RECORDS], proof_is_sub[api::RECORDS],
    proof_batch_n[api::RECORDS];  // kind: 0 no proof, 1 TC/api-proof/v1 parts, 2 batched (v2)
__device__ uint64_t proof_client[api::RECORDS];
constexpr uint32_t PROOF_MAX_BLOCKS = 256;
__device__ uint32_t proof_blk_parts[PROOF_MAX_BLOCKS], proof_blk_bytes[PROOF_MAX_BLOCKS],
    proof_blk_unproven[PROOF_MAX_BLOCKS], proof_blk_rows[PROOF_MAX_BLOCKS], proof_blk_first[PROOF_MAX_BLOCKS];
__device__ uint32_t proof_good, proof_table, proof_total_rows;
__device__ uint64_t proof_offset, proof_started;
__host__ __device__ constexpr uint32_t proof_first_fills(uint32_t depth) { return (rp::PAYLOAD-rp::HEAD-depth*rp::HASH)/rp::FILL; }
constexpr uint32_t PROOF_MORE_FILLS=(rp::PAYLOAD-rp::HEAD)/rp::FILL;
// A row's fill records (what its receipt leaf hashes before the head): its outcome's `fills`, except where fills
// carries an amount and the row has none: with TC_CREDIT, an import (a settlement's shortfall D in fills and filled,
// docs/markets.md) and a cash request (a withdraw's recovery x). The proof's
// entry then names 0 records; the head keeps its fills.
#if TC_CREDIT
#define TC_PROOF_RECORDS(r) ((r).kind == settle::IMPORT_KIND || (r).kind == auth::CASH ? 0u : (r).trade.fills)
#elif TC_UNIFIED_WORM_VM
// A unified chain's applied v2 row (kinds 19-22, stage 3): the engine's leaf binds its bound request and its head as it
// is, no fill records (tc/unified_worm.cuh worm_close), while a TICK's head counts its batch's fills: no records.
#define TC_PROOF_RECORDS(r) (auth::worm_vm_leaf_kind((r).kind) && !(r).control ? 0u : (r).trade.fills)
#else
#define TC_PROOF_RECORDS(r) ((r).trade.fills)
#endif
#if TC_CREDIT || TC_UNIFIED_WORM_VM
// The row's event leaf as its client remakes it: merkle::b::event_leaf over its `nf` fill records and the head, except an
// amount row (no records while the head's fills holds D or x), whose leaf binds its head as it is, H(event-leaf/b1 ||
// request id || head): the leaf its execution formed (settle/chain.cuh finish_credit_event; tc.cuh apply_event's
// leaf_begin). event_leaf, holding fills to the record count, refused it, so such a row went out unproven and the gateway
// never released it (found on the cards, 2 December: the short settlement's settle import). Out of line, the head
// staged in `out`, as format_b.cuh's hashing functions. Only with TC_CREDIT: without it the call below is unchanged.
static __device__ __noinline__ bool proof_event_leaf(const uint8_t* id, const FillRecord* fills, uint32_t nf,
                                                     const Outcome* o, uint8_t* out) {
  if (!nf && o->fills) {
    Sha256 h; sha_init(&h);
    sha_update(&h, merkle::b::LEAF_DOMAIN, 32);
    sha_update(&h, id, 32);
    merkle::b::outcome_head(o, out);
    sha_update(&h, out, 32);
    sha_final(&h, out);
    return true;
  }
  return merkle::b::event_leaf(id, fills, nf, o, merkle::b::RUNTIME_LEAF, out);
}
#endif
static_assert(proof_first_fills(RECEIPT_PATH)>0, "a part holds the path");
static_assert(rp::BATCH_HEAD+rp::ENTRY+RECEIPT_PATH*rp::HASH<=rp::PAYLOAD, "a batch holds one row and its path");
// The audit path's length for leaf t of m (window_path's split).
TC_FN uint32_t proof_path_depth(uint32_t m, uint32_t t) {
  uint32_t depth=0, n=m;
  while (n>1) { uint32_t k=1; while (k*2<n) k*=2; if (t<k) n=k; else { t-=k; n-=k; } ++depth; }
  return depth;
}
// Multi-proof sizes (row_proofs.py multiproof_nodes): the tree's level l has ((m - 1) >> l) + 1 nodes; node i of a
// level has a sibling i ^ 1 when that is inside the level. One leaf t needs one node at each level its node has a
// sibling; adding leaf t after the batch's highest leaf u < t adds the siblings of t's nodes below the level where
// t and u meet, less one (t's node just below that level was u's proof node there).
TC_FN bool proof_has_sibling(uint32_t m, uint32_t l, uint32_t t) { return (((t>>l)^1u)<<l) < m || ((t>>l)&1u); }
TC_FN uint32_t proof_solo_nodes(uint32_t m, uint32_t t) {
  uint32_t n=0;
  for (uint32_t l=0; (m-1)>>l; ++l) n+=proof_has_sibling(m,l,t);
  return n;
}
TC_FN int proof_added_nodes(uint32_t m, uint32_t u, uint32_t t) {
  const uint32_t meet=32-__clz(u^t);  // the level where u's and t's nodes are one
  int n=-1;
  for (uint32_t l=0; l+1<meet; ++l) n+=proof_has_sibling(m,l,t);
  return n;
}
// Node i of level l: a leaf, a perfect block the levels hold, or the right edge's last node (built from blocks).
static __device__ __noinline__ void proof_node(uint32_t m, uint32_t l, uint32_t i, uint8_t out[32]) {
  const uint32_t a=i<<l;
  if (!l) { copy32(out,proof_leaves[i]); return; }
  if (a+(1u<<l)<=m) { copy32(out,window_block(proof_leaves,proof_nodes,m,a,l)); return; }
  window_range(proof_leaves,proof_nodes,m,a,m-a,out);
}
// The multi-proof of the batch's leaves (rising) at `out`, in the verifier's order; returns how many nodes.
static __device__ __noinline__ uint32_t proof_multi(uint32_t m, uint32_t* idx, uint32_t n, uint8_t* out) {
  uint32_t written=0;
  for (uint32_t l=0, width=m; width>1; ++l, width=(width+1)/2) {
    uint32_t up=0;
    for (uint32_t a=0; a<n;) {
      const uint32_t i=idx[a];
      if (!(i&1u) && a+1<n && idx[a+1]==i+1) a+=2;
      else {
        if (!(i&1u)) { if (i+1<width) proof_node(m,l,i+1,out+32*written++); }
        else proof_node(m,l,i-1,out+32*written++);
        ++a;
      }
      idx[up++]=i>>1;
    }
    n=up;
  }
  return written;
}
