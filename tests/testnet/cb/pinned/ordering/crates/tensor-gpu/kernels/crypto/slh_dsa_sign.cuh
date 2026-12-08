#pragma once
// SLH-DSA-SHA2-128s key generation and signing (FIPS 205: Algorithms 6, 10, 9, 14, 16, 18 with Algorithm 22's pure
// interface), for the validators' identity keys: a key holder makes its
// identity key on its card and signs there, so the secret never leaves the card. Deterministic signing only (opt_rand =
// PK.seed, Algorithm 22 with no fresh randomness): the same key and message give the same signature as
// crates/tensor-slh's `sign` without addrnd, which the host check compares byte for byte.
//
// Every function below is called by all threads of one block with (rank, count) = (threadIdx.x, blockDim.x): the
// trees' leaves are spread over the block and each level waits at a __syncthreads. On the host (the byte-for-byte
// check) it runs with rank 0 and count 1. `scratch` is global memory the block shares (SIGN_SCRATCH_BYTES).
// The hashing is slh_dsa.cuh's (F, H, T_l over the PK.seed-seeded state); only the secret-side functions are new.
#include "slh_dsa.cuh"

namespace tc::crypto::slh_dsa {

constexpr uint8_t WOTS_PRF = 5, FORS_PRF = 6;                 // Table 1's address types for secret values
constexpr uint32_t SEED_BYTES = 3 * N;                        // SK.seed || SK.prf || PK.seed (Algorithm 21's inputs)
constexpr uint32_t SECRET_BYTES = 4 * N;                      // SK.seed || SK.prf || PK.seed || PK.root
constexpr uint32_t XMSS_LEAVES = 1u << TREE_HEIGHT;           // 512
constexpr uint32_t FORS_LEAVES = 1u << FORS_HEIGHT;           // 4,096
constexpr uint32_t XMSS_NODES = 2 * XMSS_LEAVES - 1;          // every level of one XMSS tree
constexpr uint32_t FORS_NODES = 2 * FORS_LEAVES - 1;          // every level of one FORS tree
constexpr uint32_t SIGN_SCRATCH_BYTES = FORS_NODES * N + FORS_TREES * N;   // one FORS tree's levels, then the roots

// The first node of level z in a tree stored level by level from the leaves (level 0) to the root.
TC_FN uint32_t level_start(uint32_t leaves, uint32_t z) {
  uint32_t at = 0;
  for (uint32_t y = 0; y < z; ++y) at += leaves >> y;
  return at;
}

// PRF(PK.seed, SK.seed, ADRS) of the SHA2 instantiation (section 11.2.1): the same compression as F, over SK.seed.
TC_FN void prf(const Context& c, const Address& a, const uint8_t* sk_seed, uint8_t* out) { f(c, a, sk_seed, out); }

// PRF_msg(SK.prf, opt_rand, M') = Trunc_n(HMAC-SHA-256(SK.prf, opt_rand || M')), M' = toByte(0, 1) || toByte(|ctx|, 1)
// || ctx || M (Algorithm 22 line 8; section 11.2.1).
TC_FN void prf_msg(const uint8_t* sk_prf, const uint8_t* opt_rand, const uint8_t* ctx, uint32_t ctx_len,
                   const uint8_t* msg, uint32_t msg_len, uint8_t R[N]) {
  uint8_t pad[64];
  for (uint32_t i = 0; i < 64; ++i) pad[i] = uint8_t((i < N ? sk_prf[i] : 0) ^ 0x36);
  const uint8_t prefix[2] = {0, uint8_t(ctx_len)};
  Sha256 s;
  sha_init(&s);
  absorb(s, pad, 64);
  absorb(s, opt_rand, N);
  absorb(s, prefix, 2);
  absorb(s, ctx, ctx_len);
  absorb(s, msg, msg_len);
  uint8_t inner[32];
  finish(s, inner);
  for (uint32_t i = 0; i < 64; ++i) pad[i] = uint8_t((i < N ? sk_prf[i] : 0) ^ 0x5c);
  sha_init(&s);
  absorb(s, pad, 64);
  absorb(s, inner, 32);
  uint8_t full[32];
  finish(s, full);
  copy(R, full, N);
}

// Algorithm 7 lines 1-9: the len base-w digits of an n-byte message and its checksum (as wots_pk_from_sig).
TC_FN void wots_digits(const uint8_t* m, uint32_t digits[LEN]) {
  base_2b(m, LG_W, LEN1, digits);
  uint32_t csum = 0;
  for (uint32_t i = 0; i < LEN1; ++i) csum += W - 1 - digits[i];
  csum <<= (8 - (LEN2 * LG_W) % 8) % 8;
  uint8_t csum_bytes[(LEN2 * LG_W + 7) / 8];
  for (uint32_t i = 0; i < sizeof(csum_bytes); ++i)
    csum_bytes[i] = uint8_t(csum >> (8 * (sizeof(csum_bytes) - 1 - i)));
  base_2b(csum_bytes, LG_W, LEN2, digits + LEN1);
}

// Algorithm 6, wots_pkGen: `adrs` has its layer, tree, type WOTS_HASH and key pair set.
TC_FN void wots_pk_gen(const Context& c, const uint8_t* sk_seed, Address adrs, uint8_t pk[N]) {
  Address sk_adrs = adrs, pk_adrs = adrs;
  set_type_and_clear(sk_adrs, WOTS_PRF);
  set_key_pair(sk_adrs, key_pair(adrs));
  set_type_and_clear(pk_adrs, WOTS_PK);
  set_key_pair(pk_adrs, key_pair(adrs));
  Sha256 t;
  hash_begin(c, pk_adrs, t);
  for (uint32_t i = 0; i < LEN; ++i) {
    uint8_t node[N];
    set_chain(sk_adrs, i);
    prf(c, sk_adrs, sk_seed, node);
    set_chain(adrs, i);
    chain(node, 0, W - 1, c, adrs);
    absorb(t, node, N);
  }
  hash_end(t, pk);
}

// Algorithm 10, wots_sign of the n-byte message m: `adrs` as for wots_pk_gen; sig is len n-byte nodes.
TC_FN void wots_sign(const Context& c, const uint8_t* sk_seed, Address adrs, const uint8_t* m, uint8_t* sig) {
  uint32_t digits[LEN];
  wots_digits(m, digits);
  Address sk_adrs = adrs;
  set_type_and_clear(sk_adrs, WOTS_PRF);
  set_key_pair(sk_adrs, key_pair(adrs));
  for (uint32_t i = 0; i < LEN; ++i) {
    uint8_t* node = sig + i * N;
    set_chain(sk_adrs, i);
    prf(c, sk_adrs, sk_seed, node);
    set_chain(adrs, i);
    chain(node, 0, digits[i], c, adrs);
  }
}

// Algorithm 9 for every node at once: the whole XMSS tree (layer, tree), level by level into `nodes` (XMSS_NODES),
// the root last. All threads of the block take part.
TC_FN void xmss_tree(const Context& c, const uint8_t* sk_seed, uint32_t layer, uint64_t tree, uint8_t* nodes,
                     uint32_t rank, uint32_t count) {
  for (uint32_t leaf = rank; leaf < XMSS_LEAVES; leaf += count) {
    Address a = {};
    set_layer(a, layer);
    set_tree(a, tree);
    set_type_and_clear(a, WOTS_HASH);
    set_key_pair(a, leaf);
    wots_pk_gen(c, sk_seed, a, nodes + leaf * N);
  }
  __syncthreads();
  for (uint32_t z = 1; z <= TREE_HEIGHT; ++z) {
    const uint32_t below = level_start(XMSS_LEAVES, z - 1), here = level_start(XMSS_LEAVES, z);
    for (uint32_t i = rank; i < (XMSS_LEAVES >> z); i += count) {
      Address a = {};
      set_layer(a, layer);
      set_tree(a, tree);
      set_type_and_clear(a, TREE);
      set_tree_height(a, z);
      set_tree_index(a, i);
      h(c, a, nodes + (below + 2 * i) * N, nodes + (below + 2 * i + 1) * N, nodes + (here + i) * N);
    }
    __syncthreads();
  }
}

// Algorithm 15 lines for one FORS tree t at once: its leaves (Algorithm 14, fors_skGen, then F) and every level up to
// its root, into `nodes` (FORS_NODES). Addresses as Algorithm 15: layer 0, tree idx_tree, key pair idx_leaf.
TC_FN void fors_tree(const Context& c, const uint8_t* sk_seed, const Indices& x, uint32_t t, uint8_t* nodes,
                     uint32_t rank, uint32_t count) {
  for (uint32_t j = rank; j < FORS_LEAVES; j += count) {
    const uint32_t index = t * FORS_LEAVES + j;
    Address sk_adrs = fors_address(x, FORS_PRF);
    set_tree_height(sk_adrs, 0);
    set_tree_index(sk_adrs, index);
    uint8_t secret[N];
    prf(c, sk_adrs, sk_seed, secret);
    Address a = fors_address(x, FORS_TREE);
    set_tree_height(a, 0);
    set_tree_index(a, index);
    f(c, a, secret, nodes + j * N);
  }
  __syncthreads();
  for (uint32_t z = 1; z <= FORS_HEIGHT; ++z) {
    const uint32_t below = level_start(FORS_LEAVES, z - 1), here = level_start(FORS_LEAVES, z);
    for (uint32_t i = rank; i < (FORS_LEAVES >> z); i += count) {
      Address a = fors_address(x, FORS_TREE);
      set_tree_height(a, z);
      set_tree_index(a, t * (FORS_LEAVES >> z) + i);
      h(c, a, nodes + (below + 2 * i) * N, nodes + (below + 2 * i + 1) * N, nodes + (here + i) * N);
    }
    __syncthreads();
  }
}

// Algorithm 21's key from its 48 seed bytes: sk = SK.seed || SK.prf || PK.seed || PK.root, pk = PK.seed || PK.root.
// PK.root is the root of the top XMSS tree (layer d - 1, tree 0; Algorithm 18 lines 1-3).
TC_FN void keygen(const uint8_t seed[SEED_BYTES], uint8_t sk[SECRET_BYTES], uint8_t pk[PUBLIC_BYTES], uint8_t* scratch,
                  uint32_t rank, uint32_t count) {
  Context c;
  context_init(c, seed + 2 * N);
  xmss_tree(c, seed, LAYERS - 1, 0, scratch, rank, count);
  if (rank == 0) {
    copy(sk, seed, SEED_BYTES);
    copy(sk + SEED_BYTES, scratch + level_start(XMSS_LEAVES, TREE_HEIGHT) * N, N);
    copy(pk, sk + 2 * N, PUBLIC_BYTES);
  }
  __syncthreads();
}

// Algorithms 22 and 19: the pure, deterministic signature of msg under ctx (|ctx| <= 255): R || SIG_FORS || SIG_HT,
// SIGNATURE_BYTES into sig. Every thread of the block calls it; sig is complete for all of them when it returns.
TC_FN void sign(const uint8_t sk[SECRET_BYTES], const uint8_t* ctx, uint32_t ctx_len, const uint8_t* msg,
                uint32_t msg_len, uint8_t* sig, uint8_t* scratch, uint32_t rank, uint32_t count) {
  const uint8_t* sk_seed = sk;
  const uint8_t* pk = sk + 2 * N;                    // PK.seed || PK.root
  if (rank == 0) prf_msg(sk + N, pk, ctx, ctx_len, msg, msg_len, sig);   // R, opt_rand = PK.seed (deterministic)
  __syncthreads();
  Indices x;
  digest_indices(pk, sig, ctx, ctx_len, msg, msg_len, x);
  Context c;
  context_init(c, pk);
  // SIG_FORS (Algorithm 16): tree t signs digit md_t with its secret value and its authentication path.
  uint32_t digits[FORS_TREES];
  base_2b(x.md, FORS_HEIGHT, FORS_TREES, digits);
  uint8_t* roots = scratch + FORS_NODES * N;
  for (uint32_t t = 0; t < FORS_TREES; ++t) {
    fors_tree(c, sk_seed, x, t, scratch, rank, count);
    if (rank == 0) {
      uint8_t* part = sig + N + t * FORS_PART_BYTES;
      const uint32_t idx = digits[t];
      Address sk_adrs = fors_address(x, FORS_PRF);
      set_tree_height(sk_adrs, 0);
      set_tree_index(sk_adrs, t * FORS_LEAVES + idx);
      prf(c, sk_adrs, sk_seed, part);
      for (uint32_t z = 0; z < FORS_HEIGHT; ++z)
        copy(part + N + z * N, scratch + (level_start(FORS_LEAVES, z) + ((idx >> z) ^ 1)) * N, N);
      copy(roots + t * N, scratch + level_start(FORS_LEAVES, FORS_HEIGHT) * N, N);
    }
    __syncthreads();
  }
  // PK_FORS (Algorithm 17 lines 21-24 from the roots): the message the hypertree signs.
  uint8_t node[N];
  fors_public(pk, x, roots, node);
  // SIG_HT (Algorithm 12): layer by layer, each XMSS tree signs the node below with its leaf and authentication path.
  for (uint32_t layer = 0; layer < LAYERS; ++layer) {
    uint64_t tree;
    uint32_t leaf;
    layer_position(x, layer, tree, leaf);
    xmss_tree(c, sk_seed, layer, tree, scratch, rank, count);
    uint8_t* part = sig + HT_OFFSET + layer * XMSS_BYTES;
    if (rank == 0) {
      Address a = {};
      set_layer(a, layer);
      set_tree(a, tree);
      set_type_and_clear(a, WOTS_HASH);
      set_key_pair(a, leaf);
      wots_sign(c, sk_seed, a, node, part);
      for (uint32_t z = 0; z < TREE_HEIGHT; ++z)
        copy(part + LEN * N + z * N, scratch + (level_start(XMSS_LEAVES, z) + ((leaf >> z) ^ 1)) * N, N);
    }
    copy(node, scratch + level_start(XMSS_LEAVES, TREE_HEIGHT) * N, N);   // this tree's root signs the next layer
    __syncthreads();
  }
}

}  // namespace tc::crypto::slh_dsa
