#pragma once
// SLH-DSA-SHA2-128s signature verification (FIPS 205, August 2024) as device
// code. Verification only: no signing and no secret key ever reaches this file.
// Every input is public, so nothing here is constant-time.
//
// Functions follow FIPS 205 by algorithm number: 4 base_2b, 5 chain,
// 8 wots_pkFromSig, 11 xmss_pkFromSig, 13 ht_verify (layer_root, one layer at
// a time), 17 fors_pkFromSig (fors_tree_root, one tree at a time, then
// fors_public), 20 slh_verify_internal and 24 slh_verify (pure, with a context
// string). Hashes are the security-category-1 SHA2 instantiation of section
// 11.2.1 on the 22-byte compressed address ADRSc (section 11.2, Figure 18,
// Table 3), all fields big-endian. HashSLH-DSA (Algorithms 23 and 25) is not
// provided. Known answers: slh_dsa_vectors.cuh (NIST ACVP); fixture:
// slh_dsa_selftest.cu (host run: tests/slh_dsa_host.sh).
//
// Two ways in, one implementation. verify / verify_internal take the whole
// 7,856-byte signature and compute bottom up (signed_node: FORS, then layers 0
// to 6, compared with PK.root). The piece API (end of file;
// docs/keys-and-identity.md) takes the same signature as 12
// pieces of at most 736 bytes, top down: each piece claims the node the layer
// below must produce and is checked, when it arrives, against a node an
// earlier piece (or PK.root) already authenticated. Both run the same
// layer_root, fors_tree_root_at and fors_public_at on the same Indices.
//
// One thread verifies one signature. Later, a warp could split the work: the 35
// WOTS+ chains of a layer are independent (Algorithm 8 lines 8-11; T_len then
// takes the 35 end nodes in chain order), as are the 14 FORS trees (Algorithm 17
// lines 2-20; T_k takes the roots in tree order). The 7 hypertree layers are
// sequential: each signs the root of the layer below.
#include "../tc.cuh"

namespace tc::crypto::slh_dsa {
// FIPS 205 Table 2, SLH-DSA-SHA2-128s, and equations 5.1-5.4.
constexpr uint32_t N = 16;            // n
constexpr uint32_t HEIGHT = 63;       // h
constexpr uint32_t LAYERS = 7;        // d
constexpr uint32_t TREE_HEIGHT = 9;   // h' = h / d
constexpr uint32_t FORS_HEIGHT = 12;  // a
constexpr uint32_t FORS_TREES = 14;   // k
constexpr uint32_t LG_W = 4, W = 16;  // lg_w, w = 2^lg_w
constexpr uint32_t DIGEST_BYTES = 30; // m
constexpr uint32_t LEN1 = 32, LEN2 = 3, LEN = 35;
constexpr uint32_t PUBLIC_BYTES = 32, SIGNATURE_BYTES = 7856;
constexpr uint32_t FORS_PART_BYTES = (FORS_HEIGHT + 1) * N;     // one tree's sk || AUTH, 208
constexpr uint32_t FORS_BYTES = FORS_TREES * FORS_PART_BYTES;   // SIG_FORS, 2,912
constexpr uint32_t XMSS_BYTES = (TREE_HEIGHT + LEN) * N;        // one XMSS signature, 704
constexpr uint32_t HT_OFFSET = N + FORS_BYTES;                  // SIG_HT in the signature, 2,928
static_assert(TREE_HEIGHT * LAYERS == HEIGHT, "h' = h / d");
static_assert(LEN1 == 8 * N / LG_W && LEN == LEN1 + LEN2, "equations 5.2 and 5.4");
static_assert((1 + FORS_TREES * (1 + FORS_HEIGHT) + HEIGHT + LAYERS * LEN) * N == SIGNATURE_BYTES,
              "Algorithm 20 line 1");
static_assert(HT_OFFSET + LAYERS * XMSS_BYTES == SIGNATURE_BYTES, "R || SIG_FORS || SIG_HT");
// Algorithm 20 lines 9-11: md, then the tree index, then the leaf index.
constexpr uint32_t MD_BYTES = (FORS_TREES * FORS_HEIGHT + 7) / 8;             // 21
constexpr uint32_t TREE_INDEX_BYTES = (HEIGHT - HEIGHT / LAYERS + 7) / 8;     // 7
constexpr uint32_t LEAF_INDEX_BYTES = (HEIGHT + 8 * LAYERS - 1) / (8 * LAYERS); // 2
static_assert(MD_BYTES + TREE_INDEX_BYTES + LEAF_INDEX_BYTES == DIGEST_BYTES, "m");

// Address types (section 4.2).
constexpr uint8_t WOTS_HASH = 0, WOTS_PK = 1, TREE = 2, FORS_TREE = 3, FORS_ROOTS = 4;

// ADRSc = ADRS[3] || ADRS[8:16] || ADRS[19] || ADRS[20:32] (section 11.2):
// [0] layer, [1..8] tree address, [9] type, [10..13] key pair address,
// [14..17] chain address or tree height, [18..21] hash address or tree index.
// The setters are Table 3's.
struct Address {
  uint8_t b[22];
};
TC_FN void put32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v);
}
TC_FN uint32_t get32(const uint8_t* p) {
  return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
}
TC_FN void set_layer(Address& a, uint32_t layer) { a.b[0] = uint8_t(layer); }
TC_FN void set_tree(Address& a, uint64_t tree) {
  for (uint32_t i = 0; i < 8; ++i) a.b[1 + i] = uint8_t(tree >> (56 - 8 * i));
}
TC_FN void set_type_and_clear(Address& a, uint8_t type) {
  a.b[9] = type;
  for (uint32_t i = 10; i < 22; ++i) a.b[i] = 0;
}
TC_FN void set_key_pair(Address& a, uint32_t i) { put32(a.b + 10, i); }
TC_FN uint32_t key_pair(const Address& a) { return get32(a.b + 10); }
TC_FN void set_chain(Address& a, uint32_t i) { put32(a.b + 14, i); }
TC_FN void set_tree_height(Address& a, uint32_t i) { put32(a.b + 14, i); }
TC_FN void set_hash(Address& a, uint32_t i) { put32(a.b + 18, i); }
TC_FN void set_tree_index(Address& a, uint32_t i) { put32(a.b + 18, i); }
TC_FN uint32_t tree_index(const Address& a) { return get32(a.b + 18); }

TC_FN void copy(uint8_t* out, const uint8_t* in, uint32_t len) {
  for (uint32_t i = 0; i < len; ++i) out[i] = in[i];
}
TC_FN bool same(const uint8_t* a, const uint8_t* b, uint32_t len) {
  bool equal = true;
  for (uint32_t i = 0; i < len; ++i) equal &= a[i] == b[i];
  return equal;
}

// Every SHA-256 call goes through these two, out of line, so the kernel holds
// one copy of tc.cuh's SHA-256 code; inlined at each call site it took ptxas
// 84 s and made a 4.5 MB fatbin.
static __device__ __noinline__ void absorb(Sha256& s, const uint8_t* data, uint32_t len) {
  sha_update(&s, data, len);
}
static __device__ __noinline__ void finish(Sha256& s, uint8_t out[32]) { sha_final(&s, out); }

// F, H and T_l (section 11.2.1) are all
//   Trunc_n(SHA-256(PK.seed || toByte(0, 64 - n) || ADRSc || input)).
// The first 64 bytes are the same for every call of one verification: their
// compressed state is computed once (Context::seeded) and copied for each call.
struct Context {
  Sha256 seeded;
};
TC_FN void context_init(Context& c, const uint8_t* pk_seed) {
  const uint8_t zeros[64 - N] = {};
  sha_init(&c.seeded);
  absorb(c.seeded, pk_seed, N);
  absorb(c.seeded, zeros, sizeof(zeros));
}
TC_FN void hash_begin(const Context& c, const Address& a, Sha256& s) {
  s = c.seeded;
  absorb(s, a.b, sizeof(a.b));
}
TC_FN void hash_end(Sha256& s, uint8_t* out) {
  uint8_t full[32];
  finish(s, full);
  for (uint32_t i = 0; i < N; ++i) out[i] = full[i];
}
// F(PK.seed, ADRS, M1). `out` may alias `in`: the input is absorbed first.
TC_FN void f(const Context& c, const Address& a, const uint8_t* in, uint8_t* out) {
  Sha256 s;
  hash_begin(c, a, s);
  absorb(s, in, N);
  hash_end(s, out);
}
// H(PK.seed, ADRS, left || right). `out` may alias either input.
TC_FN void h(const Context& c, const Address& a, const uint8_t* left, const uint8_t* right,
             uint8_t* out) {
  Sha256 s;
  hash_begin(c, a, s);
  absorb(s, left, N);
  absorb(s, right, N);
  hash_end(s, out);
}

// Algorithm 4: the first out_len b-bit big-endian fields of x (b <= 24).
TC_FN void base_2b(const uint8_t* x, uint32_t b, uint32_t out_len, uint32_t* out) {
  uint32_t in = 0, bits = 0, total = 0;
  for (uint32_t i = 0; i < out_len; ++i) {
    while (bits < b) {
      total = (total << 8) + x[in++];
      bits += 8;
    }
    bits -= b;
    out[i] = (total >> bits) & ((1u << b) - 1);
  }
}

// Algorithm 5: F iterated s times on x in place, from chain position i.
TC_FN void chain(uint8_t* x, uint32_t i, uint32_t s, const Context& c, Address& adrs) {
  for (uint32_t j = i; j < i + s; ++j) {
    set_hash(adrs, j);
    f(c, adrs, x, x);
  }
}

// Algorithm 8: the WOTS+ public key from an n-byte message and its signature.
// T_len absorbs each chain's end node as it is computed (lines 8-15), so the
// len n-byte array tmp is never stored. Its address (lines 12-14) depends only
// on the layer, tree and key pair, which are set before the loop.
TC_FN void wots_pk_from_sig(const uint8_t* sig, const uint8_t* m, const Context& c, Address& adrs,
                            uint8_t* pk) {
  uint32_t msg[LEN];
  base_2b(m, LG_W, LEN1, msg);
  uint32_t csum = 0;
  for (uint32_t i = 0; i < LEN1; ++i) csum += W - 1 - msg[i];
  csum <<= (8 - (LEN2 * LG_W) % 8) % 8;
  uint8_t csum_bytes[(LEN2 * LG_W + 7) / 8];
  for (uint32_t i = 0; i < sizeof(csum_bytes); ++i)
    csum_bytes[i] = uint8_t(csum >> (8 * (sizeof(csum_bytes) - 1 - i)));
  base_2b(csum_bytes, LG_W, LEN2, msg + LEN1);

  Address pk_adrs = adrs;
  set_type_and_clear(pk_adrs, WOTS_PK);
  set_key_pair(pk_adrs, key_pair(adrs));
  Sha256 t;
  hash_begin(c, pk_adrs, t);
  for (uint32_t i = 0; i < LEN; ++i) {
    uint8_t node[N];
    for (uint32_t j = 0; j < N; ++j) node[j] = sig[i * N + j];
    set_chain(adrs, i);
    chain(node, msg[i], W - 1 - msg[i], c, adrs);
    absorb(t, node, N);
  }
  hash_end(t, pk);
}

// Algorithm 11: an XMSS root from a signature SIG_XMSS = sig || AUTH on m.
// `root` may alias `m`: m is read before root is written.
TC_FN void xmss_pk_from_sig(uint32_t idx, const uint8_t* sig_xmss, const uint8_t* m, const Context& c,
                            Address& adrs, uint8_t* root) {
  set_type_and_clear(adrs, WOTS_HASH);
  set_key_pair(adrs, idx);
  uint8_t node[N];
  wots_pk_from_sig(sig_xmss, m, c, adrs, node);
  set_type_and_clear(adrs, TREE);
  set_tree_index(adrs, idx);
  const uint8_t* auth = sig_xmss + LEN * N;
  for (uint32_t k = 0; k < TREE_HEIGHT; ++k) {
    set_tree_height(adrs, k + 1);
    if (((idx >> k) & 1) == 0) {
      set_tree_index(adrs, tree_index(adrs) / 2);
      h(c, adrs, node, auth + k * N, node);
    } else {
      set_tree_index(adrs, (tree_index(adrs) - 1) / 2);
      h(c, adrs, auth + k * N, node, node);
    }
  }
  for (uint32_t i = 0; i < N; ++i) root[i] = node[i];
}

// Algorithm 20 lines 7-11: the digest split into md, the tree index and the
// leaf index. `zero` is explicit padding, always 0, so every byte of a state
// that holds Indices (PieceState, in consensus state) is defined.
struct Indices {
  uint64_t idx_tree; // 54 bits
  uint32_t idx_leaf; // 9 bits
  uint8_t md[MD_BYTES];
  uint8_t zero[7];
};
static_assert(sizeof(Indices) == 8 + 4 + MD_BYTES + 7, "Indices has no implicit padding");

// Algorithm 20 lines 7-11, once `inner` has absorbed R || PK.seed || PK.root
// || M (the inner SHA-256 of H_msg, section 11.2.1). One out-of-line copy
// serves both interfaces.
static __device__ __noinline__ void digest_split(const uint8_t* pk, const uint8_t* R, Sha256& inner,
                                                 Indices& out) {
  uint8_t inner_hash[32];
  finish(inner, inner_hash);
  // H_msg = MGF1-SHA-256(R || PK.seed || inner_hash, m): RFC 8017 B.2.1, the
  // counter a 4-byte big-endian string from 0. m = 30 needs counter 0 only.
  uint8_t digest[DIGEST_BYTES];
  for (uint32_t counter = 0, done = 0; done < DIGEST_BYTES; ++counter) {
    uint8_t count[4], block[32];
    put32(count, counter);
    Sha256 s;
    sha_init(&s);
    absorb(s, R, N);
    absorb(s, pk, N);
    absorb(s, inner_hash, sizeof(inner_hash));
    absorb(s, count, sizeof(count));
    finish(s, block);
    for (uint32_t i = 0; i < 32 && done < DIGEST_BYTES; ++i) digest[done++] = block[i];
  }
  uint64_t idx_tree = 0;
  for (uint32_t i = 0; i < TREE_INDEX_BYTES; ++i) idx_tree = idx_tree << 8 | digest[MD_BYTES + i];
  out.idx_tree = idx_tree & ((uint64_t(1) << (HEIGHT - HEIGHT / LAYERS)) - 1);
  uint32_t idx_leaf = 0;
  for (uint32_t i = 0; i < LEAF_INDEX_BYTES; ++i)
    idx_leaf = idx_leaf << 8 | digest[MD_BYTES + TREE_INDEX_BYTES + i];
  out.idx_leaf = idx_leaf & ((1u << TREE_HEIGHT) - 1);
  copy(out.md, digest, MD_BYTES);
  for (uint32_t i = 0; i < sizeof(out.zero); ++i) out.zero[i] = 0;
}

// Algorithm 24 lines 2-3 with Algorithm 20 lines 7-11: H_msg over R, PK and
// M' = toByte(0, 1) || toByte(|ctx|, 1) || ctx || M (pure, absorbed piece by
// piece, never copied), split. The caller has checked |ctx| <= 255
// (Algorithm 24 line 1).
TC_FN void digest_indices(const uint8_t pk[PUBLIC_BYTES], const uint8_t R[N], const uint8_t* ctx,
                          uint32_t ctx_len, const uint8_t* msg, uint32_t msg_len, Indices& out) {
  const uint8_t prefix[2] = {0, uint8_t(ctx_len)};
  Sha256 inner;
  sha_init(&inner);
  absorb(inner, R, N);
  absorb(inner, pk, PUBLIC_BYTES); // PK.seed || PK.root
  absorb(inner, prefix, sizeof(prefix));
  absorb(inner, ctx, ctx_len);
  absorb(inner, msg, msg_len);
  digest_split(pk, R, inner, out);
}
// The same for Algorithm 20's own message M (slh_verify_internal).
TC_FN void digest_indices_internal(const uint8_t pk[PUBLIC_BYTES], const uint8_t R[N], const uint8_t* msg,
                                   uint32_t msg_len, Indices& out) {
  Sha256 inner;
  sha_init(&inner);
  absorb(inner, R, N);
  absorb(inner, pk, PUBLIC_BYTES);
  absorb(inner, msg, msg_len);
  digest_split(pk, R, inner, out);
}

// Algorithm 13: the tree and leaf of hypertree layer `layer` (0..6). Layer 0
// is (idx_tree, idx_leaf) (lines 1-4); each layer above takes the low h' bits
// of the tree index below as its leaf and the rest as its tree (lines 6-7).
TC_FN void layer_position(const Indices& x, uint32_t layer, uint64_t& tree, uint32_t& leaf) {
  if (layer == 0) {
    tree = x.idx_tree;
    leaf = x.idx_leaf;
    return;
  }
  leaf = uint32_t(x.idx_tree >> (TREE_HEIGHT * (layer - 1))) & ((1u << TREE_HEIGHT) - 1);
  tree = x.idx_tree >> (TREE_HEIGHT * layer);
}

// Algorithm 13 lines 1-4 (layer 0) and 8-9 (layer j): the root of layer
// `layer`'s XMSS tree from the node m it signs and its 704-byte signature.
// `root` may alias `m`.
static __device__ __noinline__ void layer_root(const Context& c, const Indices& x, uint32_t layer,
                                               const uint8_t* m, const uint8_t* sig_xmss, uint8_t* root) {
  uint64_t tree;
  uint32_t leaf;
  layer_position(x, layer, tree, leaf);
  Address adrs = {};
  set_layer(adrs, layer);
  set_tree(adrs, tree);
  xmss_pk_from_sig(leaf, sig_xmss, m, c, adrs, root);
}

// The FORS address of Algorithm 20 lines 12-14 (layer 0, tree idx_tree, key
// pair idx_leaf) with type FORS_TREE (Algorithm 17) or FORS_ROOTS (lines 21-23).
TC_FN Address fors_address(const Indices& x, uint8_t type) {
  Address a = {};
  set_tree(a, x.idx_tree);
  set_type_and_clear(a, type);
  set_key_pair(a, x.idx_leaf);
  return a;
}

// Algorithm 17 lines 2-20 for tree i: its root from its 208-byte part of
// SIG_FORS (sk, then AUTH), at the leaf md gives it (line 1).
static __device__ __noinline__ void fors_tree_root_at(const Context& c, const Indices& x, uint32_t i,
                                                      const uint8_t* part, uint8_t* root) {
  uint32_t indices[FORS_TREES];
  base_2b(x.md, FORS_HEIGHT, FORS_TREES, indices);
  const uint32_t leaf = indices[i];
  Address adrs = fors_address(x, FORS_TREE);
  const uint8_t* auth = part + N;
  uint8_t node[N];
  set_tree_height(adrs, 0);
  set_tree_index(adrs, (i << FORS_HEIGHT) + leaf);
  f(c, adrs, part, node);
  for (uint32_t j = 0; j < FORS_HEIGHT; ++j) {
    set_tree_height(adrs, j + 1);
    if (((leaf >> j) & 1) == 0) {
      set_tree_index(adrs, tree_index(adrs) / 2);
      h(c, adrs, node, auth + j * N, node);
    } else {
      set_tree_index(adrs, (tree_index(adrs) - 1) / 2);
      h(c, adrs, auth + j * N, node, node);
    }
  }
  copy(root, node, N);
}

// Algorithm 17 lines 21-24: T_k over the k roots in tree order.
static __device__ __noinline__ void fors_public_at(const Context& c, const Indices& x, const uint8_t* roots,
                                                   uint8_t* pk_fors) {
  Sha256 t;
  hash_begin(c, fors_address(x, FORS_ROOTS), t);
  absorb(t, roots, FORS_TREES * N);
  hash_end(t, pk_fors);
}

// Bottom up from a whole signature: the node hypertree layer `top` signs. For
// top = 0 that is the FORS public key (Algorithm 20 lines 12-14), for top = j
// the root of layer j - 1 (Algorithm 13), and for top = LAYERS the root the
// signature claims for PK.root.
static __device__ __noinline__ void signed_node(const Context& c, const Indices& x, const uint8_t* sig,
                                                uint32_t top, uint8_t* node) {
  uint8_t roots[FORS_TREES * N];
  for (uint32_t i = 0; i < FORS_TREES; ++i)
    fors_tree_root_at(c, x, i, sig + N + i * FORS_PART_BYTES, roots + i * N);
  fors_public_at(c, x, roots, node);
  for (uint32_t j = 0; j < top; ++j) layer_root(c, x, j, node, sig + HT_OFFSET + j * XMSS_BYTES, node);
}

// Algorithm 20 from line 12, for a signature of the right length (line 1).
static __device__ __noinline__ bool verify_indices(const uint8_t* pk, const uint8_t* sig, const Indices& x) {
  Context c;
  context_init(c, pk);
  uint8_t root[N];
  signed_node(c, x, sig, LAYERS, root);
  return same(root, pk + N, N);
}

// Algorithm 20, slh_verify_internal(M, SIG, PK). pk = PK.seed || PK.root.
TC_FN bool verify_internal(const uint8_t pk[PUBLIC_BYTES], const uint8_t* msg, uint32_t msg_len,
                           const uint8_t* sig, uint32_t sig_len) {
  if (sig_len != SIGNATURE_BYTES) return false;
  Indices x;
  digest_indices_internal(pk, sig, msg, msg_len, x); // R = sig[0:n]
  return verify_indices(pk, sig, x);
}

// Algorithm 24, slh_verify(M, SIG, ctx, PK): pure SLH-DSA with a context
// string.
TC_FN bool verify(const uint8_t pk[PUBLIC_BYTES], const uint8_t* msg, uint32_t msg_len,
                  const uint8_t* ctx, uint32_t ctx_len, const uint8_t* sig, uint32_t sig_len) {
  if (ctx_len > 255 || sig_len != SIGNATURE_BYTES) return false;
  Indices x;
  digest_indices(pk, sig, ctx, ctx_len, msg, msg_len, x);
  return verify_indices(pk, sig, x);
}

// The per-step functions with their own Context, for the piece API's callers.
// xmss_root: layer `layer`'s root from the 16-byte node it signs and its
// 704-byte signature (35 WOTS+ chains, then 9 AUTH nodes).
TC_FN void xmss_root(const uint8_t pk[PUBLIC_BYTES], const Indices& x, uint32_t layer, const uint8_t message[N],
                     const uint8_t xmss_sig[XMSS_BYTES], uint8_t root[N]) {
  Context c;
  context_init(c, pk);
  layer_root(c, x, layer, message, xmss_sig, root);
}
// fors_tree_root: FORS tree `tree`'s root from its 208-byte part (sk, then 12 AUTH nodes).
TC_FN void fors_tree_root(const uint8_t pk[PUBLIC_BYTES], const Indices& x, uint32_t tree,
                          const uint8_t part[FORS_PART_BYTES], uint8_t root[N]) {
  Context c;
  context_init(c, pk);
  fors_tree_root_at(c, x, tree, part, root);
}
// fors_public: T_k over the 14 roots, the FORS public key.
TC_FN void fors_public(const uint8_t pk[PUBLIC_BYTES], const Indices& x, const uint8_t roots[FORS_TREES * N],
                       uint8_t pk_fors[N]) {
  Context c;
  context_init(c, pk);
  fors_public_at(c, x, roots, pk_fors);
}

// ---- The signature in 12 pieces, verified top down -------------------------
// The SLH_PART payloads, without the
// request id the protocol puts in front:
//   piece 0      736 B  R || claimed root of layer 5 || layer 6's XMSS signature
//   pieces 1-5   720 B  claimed root of layer L - 1 || layer L's XMSS signature, L = 6 - piece
//   piece 6      720 B  claimed FORS public key || layer 0's XMSS signature
//   piece 7      640 B  the 14 claimed FORS roots || FORS trees 0 and 1
//   pieces 8-11  624 B  FORS trees 3(piece - 8) + 2 .. + 4
// 8,192 bytes in all: the 7,856 of the signature and 21 claimed nodes. Piece p
// is accepted only as the next piece, at its exact length, and only if what it
// computes equals a node already authenticated: PK.root for piece 0, the root
// piece p - 1 claimed for pieces 1-6, T_k of its own claimed roots = the FORS
// key for piece 7 (whose trees then match their claimed roots), the roots
// piece 7 claimed for pieces 8-11. Accepting all 12 means each claimed node is
// what verify's bottom-up pass computes from the same bytes, so piecewise and
// whole verification accept exactly the same signatures.
//
// R and the indices: pieces_begin hashes the message with piece 0's R (the
// digest needs R first, so nothing can be hashed before piece 0 arrives) and
// stores R; piece_check(0) refuses a piece 0 whose R is not that R. A caller
// that wants a refused piece 0 to leave its state untouched runs pieces_begin
// and piece_check(0) on a copy and keeps the copy only if the piece is accepted.
// Piece 0's check authenticates only the 9 bits of the indices that pick
// layer 6's leaf, not R itself: R is authenticated only once the FORS pieces
// pass. A piece 0 with another R that keeps that leaf (about 512 tries) is
// accepted, and the honest pieces after it are then refused.
constexpr uint32_t PIECES = 12;
constexpr uint32_t FORS_PIECE = LAYERS;                 // piece 7
constexpr uint32_t FORS_IN_PIECE_7 = 2, FORS_PER_PIECE = 3;
static_assert(FORS_IN_PIECE_7 + (PIECES - FORS_PIECE - 1) * FORS_PER_PIECE == FORS_TREES, "every FORS tree");

TC_FN uint32_t piece_bytes(uint32_t piece) {
  if (piece == 0) return N + N + XMSS_BYTES;                                      // 736
  if (piece < FORS_PIECE) return N + XMSS_BYTES;                                  // 720
  if (piece == FORS_PIECE) return FORS_TREES * N + FORS_IN_PIECE_7 * FORS_PART_BYTES; // 640
  if (piece < PIECES) return FORS_PER_PIECE * FORS_PART_BYTES;                    // 624
  return 0;
}
// The first FORS tree a FORS piece (7..11) carries.
TC_FN uint32_t piece_first_tree(uint32_t piece) {
  return piece == FORS_PIECE ? 0 : FORS_IN_PIECE_7 + FORS_PER_PIECE * (piece - FORS_PIECE - 1);
}

// 304 bytes, no implicit padding: every byte is defined.
struct PieceState {
  Indices x;                          // from the message and R (pieces_begin)
  uint8_t R[N];                       // the R x came from; piece 0 must carry it
  uint8_t expect[N];                  // what the next hypertree piece must produce: PK.root, then the
                                      // root of the layer below, then (after piece 6) the FORS key
  uint8_t fors_roots[FORS_TREES * N]; // the 14 FORS roots piece 7 authenticated
  uint32_t next;                      // the piece accepted next; PIECES when all 12 are checked
  uint32_t failed;                    // nonzero: pieces_begin's input can never verify (|ctx| > 255),
                                      // so no piece is accepted. A refused piece never sets it.
};
static_assert(sizeof(PieceState) == sizeof(Indices) + 2 * N + FORS_TREES * N + 8, "no implicit padding");

TC_FN void pieces_reset(PieceState& st, const uint8_t* pk, const uint8_t* R, uint32_t failed) {
  copy(st.R, R, N);
  copy(st.expect, pk + N, N); // PK.root
  for (uint32_t i = 0; i < FORS_TREES * N; ++i) st.fors_roots[i] = 0;
  st.next = 0;
  st.failed = failed;
}
// Start (or restart) a piecewise verification of the pure interface (Algorithm
// 24) for message msg with context ctx, from piece 0's R (its first 16 bytes).
TC_FN void pieces_begin(PieceState& st, const uint8_t pk[PUBLIC_BYTES], const uint8_t* ctx, uint32_t ctx_len,
                        const uint8_t* msg, uint32_t msg_len, const uint8_t R[N]) {
  if (ctx_len > 255) { // Algorithm 24 line 1
    st.x = Indices{};
    pieces_reset(st, pk, R, 1);
    return;
  }
  digest_indices(pk, R, ctx, ctx_len, msg, msg_len, st.x);
  pieces_reset(st, pk, R, 0);
}
// The same for the internal interface (Algorithm 20's own M; the known-answer tests use it).
TC_FN void pieces_begin_internal(PieceState& st, const uint8_t pk[PUBLIC_BYTES], const uint8_t* msg,
                                 uint32_t msg_len, const uint8_t R[N]) {
  digest_indices_internal(pk, R, msg, msg_len, st.x);
  pieces_reset(st, pk, R, 0);
}

// Check one piece. True: accepted, the state moved to the next piece. False:
// refused (failed state, not the next piece, wrong length, or a computed node
// that does not match), and the state is exactly as it was.
TC_FN bool piece_check(PieceState& st, const uint8_t pk[PUBLIC_BYTES], uint32_t piece, const uint8_t* payload,
                       uint32_t len) {
  if (st.failed || piece != st.next || piece >= PIECES || len != piece_bytes(piece)) return false;
  Context c;
  context_init(c, pk);
  uint8_t node[N];
  if (piece < FORS_PIECE) { // hypertree layer 6 - piece, top down
    const uint8_t* claimed = payload;
    if (piece == 0) {
      if (!same(payload, st.R, N)) return false;
      claimed += N;
    }
    layer_root(c, st.x, LAYERS - 1 - piece, claimed, claimed + N, node);
    if (!same(node, st.expect, N)) return false;
    copy(st.expect, claimed, N);
  } else if (piece == FORS_PIECE) {
    fors_public_at(c, st.x, payload, node);
    if (!same(node, st.expect, N)) return false;
    const uint8_t* trees = payload + FORS_TREES * N;
    for (uint32_t t = 0; t < FORS_IN_PIECE_7; ++t) {
      fors_tree_root_at(c, st.x, t, trees + t * FORS_PART_BYTES, node);
      if (!same(node, payload + t * N, N)) return false;
    }
    copy(st.fors_roots, payload, FORS_TREES * N);
  } else {
    const uint32_t first = piece_first_tree(piece);
    for (uint32_t t = 0; t < FORS_PER_PIECE; ++t) {
      fors_tree_root_at(c, st.x, first + t, payload + t * FORS_PART_BYTES, node);
      if (!same(node, st.fors_roots + (first + t) * N, N)) return false;
    }
  }
  st.next = piece + 1;
  return true;
}

// All 12 pieces accepted: the signature verifies.
TC_FN bool pieces_done(const PieceState& st) { return !st.failed && st.next == PIECES; }

// For clients and tests: piece `piece` (piece_bytes(piece) bytes into out) of a
// whole signature. The claimed nodes are computed bottom up from the signature
// (signed_node), so this needs the public key and the indices of the message
// (digest_indices with R = sig[0:16]) as well as the signature.
TC_FN void split_signature(const uint8_t pk[PUBLIC_BYTES], const Indices& x, const uint8_t sig[SIGNATURE_BYTES],
                           uint32_t piece, uint8_t* out) {
  if (piece >= PIECES) return;
  Context c;
  context_init(c, pk);
  if (piece < FORS_PIECE) {
    const uint32_t layer = LAYERS - 1 - piece;
    if (piece == 0) {
      copy(out, sig, N); // R
      out += N;
    }
    signed_node(c, x, sig, layer, out);
    copy(out + N, sig + HT_OFFSET + layer * XMSS_BYTES, XMSS_BYTES);
    return;
  }
  const uint32_t first = piece_first_tree(piece);
  if (piece == FORS_PIECE) {
    for (uint32_t i = 0; i < FORS_TREES; ++i)
      fors_tree_root_at(c, x, i, sig + N + i * FORS_PART_BYTES, out + i * N);
    out += FORS_TREES * N;
  }
  const uint32_t trees = piece == FORS_PIECE ? FORS_IN_PIECE_7 : FORS_PER_PIECE;
  copy(out, sig + N + first * FORS_PART_BYTES, trees * FORS_PART_BYTES);
}
} // namespace tc::crypto::slh_dsa
