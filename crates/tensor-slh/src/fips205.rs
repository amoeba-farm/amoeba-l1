//! SLH-DSA-SHA2-128s written from FIPS 205 (August 2024): key generation,
//! signing (also with a GIVEN randomizer R) and verification, for TEST
//! clients of the Amoeba L1. SHA-256 comes from `sha2`; everything else is
//! here (HMAC included). No other SLH-DSA implementation is used.
//!
//! Signing with a given R (Algorithm 19 from line 7 on) is what the L1's
//! paired-root requests need: they commit to R inside the message being
//! signed, so R cannot be PRF_msg over that message. Verification does not
//! constrain how R was made. `prf_msg` is public so a client can choose R as
//! FIPS 205 would over a message of its choice; ordinary (deterministic or
//! hedged) signing is `sign_with_r` with R = PRF_msg over the message itself.
//!
//! Functions follow FIPS 205 by algorithm number: 4 base_2b, 5 chain,
//! 6 wots_pkGen, 7 wots_sign, 8 wots_pkFromSig, 9 xmss_node, 10 xmss_sign,
//! 11 xmss_pkFromSig, 12 ht_sign, 13 ht_verify, 14 fors_skGen, 15 fors_node,
//! 16 fors_sign, 17 fors_pkFromSig, 18 slh_keygen_internal, 19
//! slh_sign_internal and 20 slh_verify_internal (the pure interface's M' is
//! the caller's). Hashes are section 11.2.1's (security category 1) on the
//! 22-byte ADRSc of section 11.2:
//!   F, H, T_l   Trunc_n(SHA-256(PK.seed || toByte(0, 64 - n) || ADRSc || M))
//!   PRF         Trunc_n(SHA-256(PK.seed || toByte(0, 64 - n) || ADRSc || SK.seed))
//!   PRF_msg     Trunc_n(HMAC-SHA-256(SK.prf, opt_rand || M))
//!   H_msg       MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M), m)
//! Checked against NIST ACVP keyGen and sigGen (tests/slh_signer_acvp.py) and
//! the device verifier (tests/slh_signer_cross.py). A TEST-client signer: not
//! constant-time, no zeroization.

use sha2::{Digest, Sha256};

// FIPS 205 Table 2, SLH-DSA-SHA2-128s: n, h, d, h', a, k, lg_w, m.
pub const N: usize = 16;
const HEIGHT: u32 = 63;
const LAYERS: u32 = 7;
const TREE_HEIGHT: u32 = 9;
const FORS_HEIGHT: u32 = 12;
const FORS_TREES: usize = 14;
const LG_W: u32 = 4;
const W: u32 = 1 << LG_W;
const DIGEST_BYTES: usize = 30;
// Equations 5.1-5.4.
const LEN1: usize = 32;
const LEN2: usize = 3;
const LEN: usize = LEN1 + LEN2;
const CSUM_BYTES: usize = (LEN2 * LG_W as usize).div_ceil(8);
// Algorithm 19 lines 7-10: md, then the tree index, then the leaf index.
const MD_BYTES: usize = (FORS_TREES * FORS_HEIGHT as usize).div_ceil(8);
const TREE_INDEX_BYTES: usize = (HEIGHT - HEIGHT / LAYERS).div_ceil(8) as usize;
const LEAF_INDEX_BYTES: usize = HEIGHT.div_ceil(8 * LAYERS) as usize;
const WOTS_BYTES: usize = LEN * N;
const XMSS_BYTES: usize = (LEN + TREE_HEIGHT as usize) * N;
const FORS_TREE_BYTES: usize = (1 + FORS_HEIGHT as usize) * N;
const FORS_BYTES: usize = FORS_TREES * FORS_TREE_BYTES;
pub const SIGNATURE_BYTES: usize = N + FORS_BYTES + LAYERS as usize * XMSS_BYTES;
pub const PK_BYTES: usize = 2 * N;
pub const SK_BYTES: usize = 4 * N;
const _: () = assert!(SIGNATURE_BYTES == 7856);
const _: () = assert!(MD_BYTES == 21 && TREE_INDEX_BYTES == 7 && LEAF_INDEX_BYTES == 2);
const _: () = assert!(MD_BYTES + TREE_INDEX_BYTES + LEAF_INDEX_BYTES == DIGEST_BYTES);
const _: () = assert!(LEN1 == 8 * N / LG_W as usize && TREE_HEIGHT * LAYERS == HEIGHT);

// Address types (section 4.2).
const WOTS_HASH: u32 = 0;
const WOTS_PK: u32 = 1;
const TREE: u32 = 2;
const FORS_TREE: u32 = 3;
const FORS_ROOTS: u32 = 4;
const WOTS_PRF: u32 = 5;
const FORS_PRF: u32 = 6;

pub type Node = [u8; N];

/// The 32-byte ADRS of section 4.2 (Figure 2), with Table 1's member functions.
#[derive(Clone, Copy, Default)]
struct Adrs([u8; 32]);

impl Adrs {
    fn put(&mut self, at: usize, value: u32) {
        self.0[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
    fn word(&self, at: usize) -> u32 {
        u32::from_be_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }
    fn set_layer_address(&mut self, layer: u32) {
        self.put(0, layer);
    }
    /// ADRS[4:16] = toByte(tree, 12).
    fn set_tree_address(&mut self, tree: u64) {
        self.0[4..8].fill(0);
        self.0[8..16].copy_from_slice(&tree.to_be_bytes());
    }
    fn set_type_and_clear(&mut self, kind: u32) {
        self.put(16, kind);
        self.0[20..32].fill(0);
    }
    fn set_key_pair_address(&mut self, i: u32) {
        self.put(20, i);
    }
    fn key_pair_address(&self) -> u32 {
        self.word(20)
    }
    fn set_chain_address(&mut self, i: u32) {
        self.put(24, i);
    }
    fn set_tree_height(&mut self, z: u32) {
        self.put(24, z);
    }
    fn set_hash_address(&mut self, i: u32) {
        self.put(28, i);
    }
    fn set_tree_index(&mut self, i: u32) {
        self.put(28, i);
    }
    fn tree_index(&self) -> u32 {
        self.word(28)
    }
    /// ADRSc = ADRS[3] || ADRS[8:16] || ADRS[19] || ADRS[20:32] (section 11.2).
    fn compressed(&self) -> [u8; 22] {
        let mut c = [0u8; 22];
        c[0] = self.0[3];
        c[1..9].copy_from_slice(&self.0[8..16]);
        c[9] = self.0[19];
        c[10..22].copy_from_slice(&self.0[20..32]);
        c
    }
}

fn trunc(full: &[u8]) -> Node {
    let mut node = [0u8; N];
    node.copy_from_slice(&full[..N]);
    node
}

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut s = Sha256::new();
    for part in parts {
        s.update(part);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&s.finalize());
    out
}

/// HMAC-SHA-256 (RFC 2104 / FIPS 198-1) for a key of at most one block.
fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    assert!(key.len() <= 64);
    let mut padded = [0u8; 64];
    padded[..key.len()].copy_from_slice(key);
    let inner_key = padded.map(|b| b ^ 0x36);
    let outer_key = padded.map(|b| b ^ 0x5c);
    let mut inner_parts: Vec<&[u8]> = Vec::with_capacity(1 + parts.len());
    inner_parts.push(&inner_key);
    inner_parts.extend_from_slice(parts);
    let inner = sha256(&inner_parts);
    sha256(&[outer_key.as_slice(), inner.as_slice()])
}

/// PRF_msg(SK.prf, opt_rand, M) = Trunc_n(HMAC-SHA-256(SK.prf, opt_rand || M)),
/// M given in parts (for pure SLH-DSA: toByte(0, 1) || toByte(|ctx|, 1) || ctx || M).
pub fn prf_msg(sk_prf: &Node, opt_rand: &Node, msg: &[&[u8]]) -> Node {
    let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + msg.len());
    parts.push(opt_rand);
    parts.extend_from_slice(msg);
    trunc(&hmac_sha256(sk_prf, &parts))
}

/// H_msg(R, PK.seed, PK.root, M) = MGF1-SHA-256(R || PK.seed || SHA-256(R ||
/// PK.seed || PK.root || M), m); MGF1 as RFC 8017 B.2.1 (4-byte big-endian
/// counter from 0).
fn h_msg(r: &Node, pk_seed: &Node, pk_root: &Node, msg: &[&[u8]]) -> [u8; DIGEST_BYTES] {
    let mut parts: Vec<&[u8]> = Vec::with_capacity(3 + msg.len());
    parts.extend_from_slice(&[r.as_slice(), pk_seed.as_slice(), pk_root.as_slice()]);
    parts.extend_from_slice(msg);
    let inner = sha256(&parts);
    let mut out = [0u8; DIGEST_BYTES];
    let mut done = 0;
    let mut counter = 0u32;
    while done < DIGEST_BYTES {
        let count = counter.to_be_bytes();
        let block = sha256(&[
            r.as_slice(),
            pk_seed.as_slice(),
            inner.as_slice(),
            count.as_slice(),
        ]);
        let take = (DIGEST_BYTES - done).min(block.len());
        out[done..done + take].copy_from_slice(&block[..take]);
        done += take;
        counter += 1;
    }
    out
}

/// Algorithm 19 lines 7-10 (and 20's): md, idx_tree and idx_leaf from the digest.
fn split_digest(digest: &[u8; DIGEST_BYTES]) -> (&[u8], u64, u32) {
    let (md, rest) = digest.split_at(MD_BYTES);
    let (tree, leaf) = rest.split_at(TREE_INDEX_BYTES);
    let idx_tree = to_int(tree) & ((1u64 << (HEIGHT - HEIGHT / LAYERS)) - 1);
    let idx_leaf = (to_int(leaf) & ((1u64 << (HEIGHT / LAYERS)) - 1)) as u32;
    (md, idx_tree, idx_leaf)
}

/// Algorithm 4: the first out.len() b-bit big-endian integers of x.
fn base_2b(x: &[u8], b: u32, out: &mut [u32]) {
    let (mut next, mut bits, mut total) = (0usize, 0u32, 0u32);
    for value in out.iter_mut() {
        while bits < b {
            total = (total << 8) | u32::from(x[next]);
            next += 1;
            bits += 8;
        }
        bits -= b;
        *value = (total >> bits) & ((1 << b) - 1);
        total &= (1 << bits) - 1;
    }
}

fn to_int(x: &[u8]) -> u64 {
    x.iter().fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// Algorithm 7 lines 1-9 (and Algorithm 8's): the message's base-w digits and checksum.
fn wots_digits(m: &Node) -> [u32; LEN] {
    let mut msg = [0u32; LEN];
    base_2b(m, LG_W, &mut msg[..LEN1]);
    let mut csum: u32 = msg[..LEN1].iter().map(|&d| W - 1 - d).sum();
    csum <<= (8 - (LEN2 as u32 * LG_W) % 8) % 8;
    let bytes = csum.to_be_bytes();
    base_2b(&bytes[4 - CSUM_BYTES..], LG_W, &mut msg[LEN1..]);
    msg
}

/// The public key pk = PK.seed || PK.root and the hashes keyed by PK.seed:
/// everything verification needs.
pub struct PublicKey {
    pk_seed: Node,
    pk_root: Node,
    /// SHA-256 after PK.seed || toByte(0, 64 - n): one block, the same for every F, H, T_l and PRF.
    seeded: Sha256,
}

impl PublicKey {
    pub fn new(pk: &[u8; PK_BYTES]) -> Self {
        Self::from_parts(trunc(&pk[..N]), trunc(&pk[N..]))
    }

    fn from_parts(pk_seed: Node, pk_root: Node) -> Self {
        let mut seeded = Sha256::new();
        seeded.update(pk_seed);
        seeded.update([0u8; 64 - N]);
        PublicKey {
            pk_seed,
            pk_root,
            seeded,
        }
    }

    pub fn to_bytes(&self) -> [u8; PK_BYTES] {
        let mut pk = [0u8; PK_BYTES];
        pk[..N].copy_from_slice(&self.pk_seed);
        pk[N..].copy_from_slice(&self.pk_root);
        pk
    }

    fn tweak(&self, adrs: &Adrs, parts: &[&[u8]]) -> Node {
        let mut s = self.seeded.clone();
        s.update(adrs.compressed());
        for part in parts {
            s.update(part);
        }
        trunc(&s.finalize())
    }
    /// F; PRF is the same with SK.seed as the input.
    fn f(&self, adrs: &Adrs, m: &Node) -> Node {
        self.tweak(adrs, &[m.as_slice()])
    }
    fn h(&self, adrs: &Adrs, left: &Node, right: &Node) -> Node {
        self.tweak(adrs, &[left.as_slice(), right.as_slice()])
    }
    fn t(&self, adrs: &Adrs, nodes: &[Node]) -> Node {
        let mut s = self.seeded.clone();
        s.update(adrs.compressed());
        for node in nodes {
            s.update(node);
        }
        trunc(&s.finalize())
    }

    /// Algorithm 5: F iterated s times from chain position i.
    fn chain(&self, mut x: Node, i: u32, s: u32, adrs: &mut Adrs) -> Node {
        for j in i..i + s {
            adrs.set_hash_address(j);
            x = self.f(adrs, &x);
        }
        x
    }

    /// T_len over the chain ends with the WOTS_PK address (Algorithm 6 lines 8-11).
    fn wots_public(&self, adrs: &Adrs, ends: &[Node; LEN]) -> Node {
        let mut pk_adrs = *adrs;
        pk_adrs.set_type_and_clear(WOTS_PK);
        pk_adrs.set_key_pair_address(adrs.key_pair_address());
        self.t(&pk_adrs, ends)
    }

    /// Algorithm 8: the WOTS+ public key from a signature of m.
    fn wots_pk_from_sig(&self, sig: &[u8], m: &Node, adrs: &mut Adrs) -> Node {
        let msg = wots_digits(m);
        let mut ends = [[0u8; N]; LEN];
        let chains = msg.iter().zip(ends.iter_mut()).zip(sig.chunks_exact(N));
        for (i, ((&digit, end), part)) in (0u32..).zip(chains) {
            adrs.set_chain_address(i);
            *end = self.chain(trunc(part), digit, W - 1 - digit, adrs);
        }
        self.wots_public(adrs, &ends)
    }

    /// Algorithm 11: the XMSS root from a signature of m with leaf idx.
    fn xmss_pk_from_sig(&self, idx: u32, sig: &[u8], m: &Node, adrs: &mut Adrs) -> Node {
        adrs.set_type_and_clear(WOTS_HASH);
        adrs.set_key_pair_address(idx);
        let (wots, auth) = sig.split_at(WOTS_BYTES);
        let mut node = self.wots_pk_from_sig(wots, m, adrs);
        adrs.set_type_and_clear(TREE);
        adrs.set_tree_index(idx);
        for (k, sibling) in (0u32..).zip(auth.chunks_exact(N)) {
            adrs.set_tree_height(k + 1);
            let sibling = trunc(sibling);
            if (idx >> k) & 1 == 0 {
                adrs.set_tree_index(adrs.tree_index() / 2);
                node = self.h(adrs, &node, &sibling);
            } else {
                adrs.set_tree_index((adrs.tree_index() - 1) / 2);
                node = self.h(adrs, &sibling, &node);
            }
        }
        node
    }

    /// Algorithm 13: whether SIG_HT is a hypertree signature of m under PK.root.
    fn ht_verify(&self, m: &Node, sig: &[u8], mut idx_tree: u64, mut idx_leaf: u32) -> bool {
        let mut adrs = Adrs::default();
        adrs.set_tree_address(idx_tree);
        let mut layers = sig.chunks_exact(XMSS_BYTES);
        let first = layers.next().expect("d >= 1");
        let mut node = self.xmss_pk_from_sig(idx_leaf, first, m, &mut adrs);
        for (j, layer) in (1u32..).zip(layers) {
            idx_leaf = (idx_tree & ((1 << TREE_HEIGHT) - 1)) as u32;
            idx_tree >>= TREE_HEIGHT;
            adrs.set_layer_address(j);
            adrs.set_tree_address(idx_tree);
            node = self.xmss_pk_from_sig(idx_leaf, layer, &node, &mut adrs);
        }
        node == self.pk_root
    }

    /// Algorithm 17: the FORS public key from a signature of md.
    fn fors_pk_from_sig(&self, sig: &[u8], md: &[u8], adrs: &mut Adrs) -> Node {
        let mut indices = [0u32; FORS_TREES];
        base_2b(md, FORS_HEIGHT, &mut indices);
        let mut roots = [[0u8; N]; FORS_TREES];
        let trees = indices
            .iter()
            .zip(roots.iter_mut())
            .zip(sig.chunks_exact(FORS_TREE_BYTES));
        for (i, ((&index, root), part)) in (0u32..).zip(trees) {
            let (sk, auth) = part.split_at(N);
            adrs.set_tree_height(0);
            adrs.set_tree_index((i << FORS_HEIGHT) + index);
            let mut node = self.f(adrs, &trunc(sk));
            for (j, sibling) in (0u32..).zip(auth.chunks_exact(N)) {
                adrs.set_tree_height(j + 1);
                let sibling = trunc(sibling);
                if (index >> j) & 1 == 0 {
                    adrs.set_tree_index(adrs.tree_index() / 2);
                    node = self.h(adrs, &node, &sibling);
                } else {
                    adrs.set_tree_index((adrs.tree_index() - 1) / 2);
                    node = self.h(adrs, &sibling, &node);
                }
            }
            *root = node;
        }
        let mut pk_adrs = *adrs;
        pk_adrs.set_type_and_clear(FORS_ROOTS);
        pk_adrs.set_key_pair_address(adrs.key_pair_address());
        self.t(&pk_adrs, &roots)
    }

    /// Algorithm 20, slh_verify_internal(M, SIG, PK), M in parts (pure
    /// SLH-DSA, Algorithm 24, passes toByte(0, 1) || toByte(|ctx|, 1) || ctx || M).
    pub fn verify(&self, msg: &[&[u8]], sig: &[u8]) -> bool {
        if sig.len() != SIGNATURE_BYTES {
            return false;
        }
        let r = trunc(sig);
        let (fors, ht) = sig[N..].split_at(FORS_BYTES);
        let digest = h_msg(&r, &self.pk_seed, &self.pk_root, msg);
        let (md, idx_tree, idx_leaf) = split_digest(&digest);
        let mut adrs = Adrs::default();
        adrs.set_tree_address(idx_tree);
        adrs.set_type_and_clear(FORS_TREE);
        adrs.set_key_pair_address(idx_leaf);
        let pk_fors = self.fors_pk_from_sig(fors, md, &mut adrs);
        self.ht_verify(&pk_fors, ht, idx_tree, idx_leaf)
    }
}

/// The secret key sk = SK.seed || SK.prf || PK.seed || PK.root (Figure 15).
pub struct Signer {
    sk_seed: Node,
    sk_prf: Node,
    public: PublicKey,
}

impl Signer {
    /// From a 64-byte sk. PK.root is used as given, not recomputed.
    pub fn new(sk: &[u8; SK_BYTES]) -> Self {
        Signer {
            sk_seed: trunc(&sk[..N]),
            sk_prf: trunc(&sk[N..]),
            public: PublicKey::from_parts(trunc(&sk[2 * N..]), trunc(&sk[3 * N..])),
        }
    }

    /// Algorithm 18, slh_keygen_internal(SK.seed, SK.prf, PK.seed): PK.root is
    /// the root of the top layer's XMSS tree (layer d - 1, tree 0).
    pub fn keygen(sk_seed: &Node, sk_prf: &Node, pk_seed: &Node) -> Self {
        let mut signer = Signer {
            sk_seed: *sk_seed,
            sk_prf: *sk_prf,
            public: PublicKey::from_parts(*pk_seed, [0u8; N]),
        };
        let mut adrs = Adrs::default();
        adrs.set_layer_address(LAYERS - 1);
        signer.public.pk_root = signer.xmss_node(0, TREE_HEIGHT, &mut adrs);
        signer
    }

    pub fn to_bytes(&self) -> [u8; SK_BYTES] {
        let mut sk = [0u8; SK_BYTES];
        sk[..N].copy_from_slice(&self.sk_seed);
        sk[N..2 * N].copy_from_slice(&self.sk_prf);
        sk[2 * N..].copy_from_slice(&self.public.to_bytes());
        sk
    }

    pub fn public(&self) -> &PublicKey {
        &self.public
    }

    pub fn pk_seed(&self) -> &Node {
        &self.public.pk_seed
    }

    pub fn sk_prf(&self) -> &Node {
        &self.sk_prf
    }

    /// PRF(PK.seed, SK.seed, ADRS).
    fn prf(&self, adrs: &Adrs) -> Node {
        self.public.f(adrs, &self.sk_seed)
    }

    /// The WOTS_PRF address of Algorithms 6 and 7 (lines 1-3 / 10-12).
    fn wots_sk_adrs(adrs: &Adrs) -> Adrs {
        let mut sk_adrs = *adrs;
        sk_adrs.set_type_and_clear(WOTS_PRF);
        sk_adrs.set_key_pair_address(adrs.key_pair_address());
        sk_adrs
    }

    /// Algorithm 6: a WOTS+ public key.
    fn wots_pk_gen(&self, adrs: &mut Adrs) -> Node {
        let mut sk_adrs = Self::wots_sk_adrs(adrs);
        let mut ends = [[0u8; N]; LEN];
        for (i, end) in (0u32..).zip(ends.iter_mut()) {
            sk_adrs.set_chain_address(i);
            let sk = self.prf(&sk_adrs);
            adrs.set_chain_address(i);
            *end = self.public.chain(sk, 0, W - 1, adrs);
        }
        self.public.wots_public(adrs, &ends)
    }

    /// Algorithm 7: a WOTS+ signature of m, into out (len * n bytes).
    fn wots_sign(&self, m: &Node, adrs: &mut Adrs, out: &mut [u8]) {
        let msg = wots_digits(m);
        let mut sk_adrs = Self::wots_sk_adrs(adrs);
        for (i, (&digit, sig)) in (0u32..).zip(msg.iter().zip(out.chunks_exact_mut(N))) {
            sk_adrs.set_chain_address(i);
            let sk = self.prf(&sk_adrs);
            adrs.set_chain_address(i);
            sig.copy_from_slice(&self.public.chain(sk, 0, digit, adrs));
        }
    }

    /// Algorithm 9: the node at height z, index i of the XMSS tree at adrs's layer and tree.
    fn xmss_node(&self, i: u32, z: u32, adrs: &mut Adrs) -> Node {
        if z == 0 {
            adrs.set_type_and_clear(WOTS_HASH);
            adrs.set_key_pair_address(i);
            return self.wots_pk_gen(adrs);
        }
        let left = self.xmss_node(2 * i, z - 1, adrs);
        let right = self.xmss_node(2 * i + 1, z - 1, adrs);
        adrs.set_type_and_clear(TREE);
        adrs.set_tree_height(z);
        adrs.set_tree_index(i);
        self.public.h(adrs, &left, &right)
    }

    /// Algorithm 10: an XMSS signature (WOTS+ signature, then AUTH) of m with leaf idx.
    fn xmss_sign(&self, m: &Node, idx: u32, adrs: &mut Adrs, out: &mut [u8]) {
        let (wots, auth) = out.split_at_mut(WOTS_BYTES);
        for (j, node) in (0u32..).zip(auth.chunks_exact_mut(N)) {
            let k = (idx >> j) ^ 1;
            node.copy_from_slice(&self.xmss_node(k, j, adrs));
        }
        adrs.set_type_and_clear(WOTS_HASH);
        adrs.set_key_pair_address(idx);
        self.wots_sign(m, adrs, wots);
    }

    /// Algorithm 12: the hypertree signature of m (d XMSS signatures, layer 0 first).
    fn ht_sign(&self, m: &Node, mut idx_tree: u64, mut idx_leaf: u32, out: &mut [u8]) {
        let mut adrs = Adrs::default();
        adrs.set_tree_address(idx_tree);
        let mut layers = out.chunks_exact_mut(XMSS_BYTES);
        let first = layers.next().expect("d >= 1");
        self.xmss_sign(m, idx_leaf, &mut adrs, first);
        let mut root = self.public.xmss_pk_from_sig(idx_leaf, first, m, &mut adrs);
        for (j, sig) in (1u32..).zip(layers) {
            idx_leaf = (idx_tree & ((1 << TREE_HEIGHT) - 1)) as u32;
            idx_tree >>= TREE_HEIGHT;
            adrs.set_layer_address(j);
            adrs.set_tree_address(idx_tree);
            self.xmss_sign(&root, idx_leaf, &mut adrs, sig);
            if j < LAYERS - 1 {
                root = self
                    .public
                    .xmss_pk_from_sig(idx_leaf, sig, &root, &mut adrs);
            }
        }
    }

    /// Algorithm 14: the FORS secret value at index idx.
    fn fors_sk_gen(&self, adrs: &Adrs, idx: u32) -> Node {
        let mut sk_adrs = *adrs;
        sk_adrs.set_type_and_clear(FORS_PRF);
        sk_adrs.set_key_pair_address(adrs.key_pair_address());
        sk_adrs.set_tree_index(idx);
        self.prf(&sk_adrs)
    }

    /// Algorithm 15: the FORS node at height z, index i (over all k trees).
    fn fors_node(&self, i: u32, z: u32, adrs: &mut Adrs) -> Node {
        if z == 0 {
            let sk = self.fors_sk_gen(adrs, i);
            adrs.set_tree_height(0);
            adrs.set_tree_index(i);
            return self.public.f(adrs, &sk);
        }
        let left = self.fors_node(2 * i, z - 1, adrs);
        let right = self.fors_node(2 * i + 1, z - 1, adrs);
        adrs.set_tree_height(z);
        adrs.set_tree_index(i);
        self.public.h(adrs, &left, &right)
    }

    /// Algorithm 16: the FORS signature of md (per tree: the secret value, then AUTH).
    fn fors_sign(&self, md: &[u8], adrs: &mut Adrs, out: &mut [u8]) {
        let mut indices = [0u32; FORS_TREES];
        base_2b(md, FORS_HEIGHT, &mut indices);
        let trees = indices.iter().zip(out.chunks_exact_mut(FORS_TREE_BYTES));
        for (i, (&index, part)) in (0u32..).zip(trees) {
            let (sk, auth) = part.split_at_mut(N);
            sk.copy_from_slice(&self.fors_sk_gen(adrs, (i << FORS_HEIGHT) + index));
            for (j, node) in (0u32..).zip(auth.chunks_exact_mut(N)) {
                let s = (index >> j) ^ 1;
                node.copy_from_slice(&self.fors_node((i << (FORS_HEIGHT - j)) + s, j, adrs));
            }
        }
    }

    /// Algorithm 19 with the randomizer R given (lines 7-21): the signature
    /// R || SIG_FORS || SIG_HT of M (in parts; pure SLH-DSA, Algorithm 22,
    /// passes toByte(0, 1) || toByte(|ctx|, 1) || ctx || M). Ordinary signing is
    /// R = prf_msg(SK.prf, opt_rand, M) (lines 3-6; opt_rand = PK.seed when
    /// deterministic).
    pub fn sign_with_r(&self, msg: &[&[u8]], r: &Node) -> Vec<u8> {
        let mut sig = vec![0u8; SIGNATURE_BYTES];
        sig[..N].copy_from_slice(r);
        let digest = h_msg(r, &self.public.pk_seed, &self.public.pk_root, msg);
        let (md, idx_tree, idx_leaf) = split_digest(&digest);
        let mut adrs = Adrs::default();
        adrs.set_tree_address(idx_tree);
        adrs.set_type_and_clear(FORS_TREE);
        adrs.set_key_pair_address(idx_leaf);
        let (fors, ht) = sig[N..].split_at_mut(FORS_BYTES);
        self.fors_sign(md, &mut adrs, fors);
        let pk_fors = self.public.fors_pk_from_sig(fors, md, &mut adrs);
        self.ht_sign(&pk_fors, idx_tree, idx_leaf, ht);
        sig
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_sha256_rfc4231_case_2() {
        // RFC 4231 test case 2: key "Jefe", data "what do ya want for nothing?".
        let data = [b"what do ya want ".as_slice(), b"for nothing?".as_slice()];
        let expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        assert_eq!(crate::hex(&hmac_sha256(b"Jefe", &data)), expected);
    }

    #[test]
    fn base_2b_reads_big_endian_fields() {
        let mut out = [0u32; 4];
        base_2b(&[0xab, 0xcd, 0xef], 12, &mut out[..2]);
        assert_eq!(&out[..2], &[0xabc, 0xdef]);
        base_2b(&[0x12, 0x34], 4, &mut out);
        assert_eq!(out, [1, 2, 3, 4]);
    }
}
