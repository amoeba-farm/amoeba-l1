#pragma once
#include "auth.cuh"
#include "../crypto/falcon_sign.cuh"
#include "../crypto/ed25519.cuh"
#include "../crypto/ed25519_fast.cuh"

namespace tc::consensus {
// The committee, the statements validators sign and the scratch their checks
// use. Split from certificates.cuh so that hot_key.cuh can build on these
// types and certificates.cuh can build on hot_key.cuh: the vote signatures are
// made and checked with the hot keys (docs/consensus.md).
using auth::equal;
// The placeholder tenure of spec 4.2 (decided 11 November): 2^20 stream
// positions, to be revisited once a handoff has been timed.
constexpr uint64_t TENURE_PLACEHOLDER = uint64_t(1) << 20;
// A history node's header (history.cuh builds, admits and names nodes). Here,
// so that the committee can read the scheme of a node from the chain that
// holds it (node_scheme, spec 2.12).
struct Node {
  uint32_t market;
  // 1: this node enters the sunset (spec 2.12): its proposal carries the
  // Falcon-quorum order (restart.cuh, SunsetOrder) and its id binds this flag.
  // In the word that was the padding after `market`: the size is unchanged.
  uint32_t sunset;
  uint64_t view, position;
  uint8_t parent[32], history[32], state[32], id[32];
#if TC_MAKER_SLOTS
  // SHA-256("amoeba/tensor/slot-section/v1" || section) of the slot section the
  // node applies at its start (spec 2 section 4.3); bound into the id.
  uint8_t slots[32];
#endif
#if TC_NODISK
  // A fresh fast key admitted by this node (docs/keys-and-identity.md): validator
  // key_validator's epoch key_epoch, its public key and purposes, granted by its Falcon root (the grant's
  // signature travels in the command, Command::key_grant). key_epoch 0: none. Bound into the id only
  // when set (history.cuh node_id), so every other node keeps its id. 48 bytes, a multiple of 16.
  uint32_t key_validator, key_epoch;
  uint64_t key_purposes;
  uint8_t key_pub[32];
#endif
#if TC_NODE_TIME
  // Agreed time: ms since the Unix epoch (UTC) of the node's start, stamped by its
  // leader, bound into the id (node_time.cuh node_id_t). Last, so offsets are unchanged.
  // time_pad keeps a Checkpoint (which holds a Node) a multiple of 16 bytes; never hashed or sent.
  uint64_t time, time_pad;
#endif
};
enum Phase : uint32_t { PREPARE = 1, PRECOMMIT = 2, COMMIT = 3, TIMEOUT = 4, NEW_VIEW = 5, PROPOSE = 6,
  // The sunset's order, Falcon v1 votes only (restart.cuh); never a valid_statement.
  SUNSET = 7 };
struct Statement {
  uint32_t market, phase;
  uint64_t view;
  uint8_t node[32], justify[32];
};
// A Falcon signature (up to 713 bytes) or a hot-key Ed25519 one (exactly 64).
// Which of the two a statement needs is never read off the signature: it is
// the scheme the verifier's committee is in (Committee::falcon_votes).
struct Signature {
  uint32_t signer, length;
  uint8_t bytes[crypto::falcon::SIGNATURE_MAX_BYTES];
};
struct Vote { Statement statement; Signature signature; };
template<uint32_t N> struct Certificate {
  Statement statement;
  uint32_t count;
  Signature signatures[N];
};
constexpr uint32_t IDENTITY_KEY_BYTES = 32;   // an SLH-DSA-SHA2-128s public key: PK.seed || PK.root
template<uint32_t N> struct alignas(16) Committee {
  uint8_t genesis[32];
  uint8_t keys[N][crypto::falcon::PUBLIC_BYTES];
  uint64_t weights[N], total, quorum;
  // Each validator's hot key and the purposes its Falcon root granted it
  // (hot_key.cuh), set only by accept_hot_grant(s). 32 bytes a validator and
  // an even count of words, so the structure grows by a multiple of 16 for any N.
  uint8_t hot[N][32];
  uint64_t hot_purposes[(N + 1) / 2 * 2];
  // grant_id of each accepted grant: SHA-256 of its own domain and the exact
  // bytes the Falcon root signed. A hot vote binds its signer's (fast-key votes,
  // spec section 2.1/2.3).
  uint8_t grant_ids[N][32];
  // Which scheme votes are signed and checked under. falcon_votes 1: the
  // Falcon roots for every statement (statement v1, bound to `regime`): after
  // a halt, a stop, or in a regime a fallback began. 0: each statement's node
  // decides (node_scheme): the Falcon roots for the sunset's node and its
  // descendants, the hot keys (statement v2) for every other node. Set by the
  // runtime state of the validator holding this copy, never by a message.
  uint64_t regime;
  uint32_t falcon_votes, sunset_committed;
  // The chain node_scheme reads (spec 2.12 "Where it takes effect", finding 11
  // of the fallback review): the holder's history entries, each beginning
  // with its Node, `chain_stride` bytes apart, `*chain_count` of them; null
  // when no chain is bound (a check outside any replica: the hot keys). Set
  // by bind_chain (history.cuh) from the holder's own tree, never hashed:
  // what a check answers is bound by the scheme it applied (vote_key).
  // sunset_committed and `sunset`: the sunset's node, once the holder's
  // committed chain holds it (RuntimeState), for nodes the tree has let go of.
  // base / base_view: the node a regime a fallback began starts from (F); its
  // unsigned base certificate stands in for the genesis certificate.
  const uint8_t* chain;
  const uint32_t* chain_count;
  uint64_t chain_stride, base_view;
  uint8_t sunset[32], base[32];
  // Each granted hot key's table for the fixed-sequence verifier
  // (crypto/ed25519_fast.cuh), built once when its grant is accepted.
  crypto::ed25519::fast::KeyTable<2> hot_tables[N];
  // The genesis configuration's identity (`configure`: the roots, the
  // committee's keys and weights, the network). The hot-key grants sign it
  // and the hot keys are derived from it (hot_key.cuh), so it cannot hash
  // the grants itself. `genesis` equals it until bind_grants (hot_key.cuh)
  // makes `genesis` the identity that also commits to every grant: what a
  // chain loaded from a committee description (runtime/genesis.cuh) signs,
  // hashes and journals under. Last, so every other offset is as it was.
  uint8_t configuration[32];
#if TC_NODISK
  // Keys admitted after the genesis (section 18), from the holder's decided state (RuntimeState,
  // sync_committee): validator i's key in force for a statement of view v is `hot[i]` when v > key_view[i] + 1,
  // none when v = key_view[i] + 1 (section 35), else `prev_hot[i]` (key_epoch[i] 0: no admission yet, `hot[i]`
  // for every view). prev_tables_ok[i]: the
  // previous key is the genesis key, whose fast table is `hot_tables[i]`; a key admitted later is checked
  // by the scalar verifier. 8-byte words in even counts, 32-byte rows: the size grows by a multiple of 16.
  uint8_t prev_hot[N][32], prev_grant_ids[N][32];
  uint64_t key_view[(N + 1) / 2 * 2], key_epoch[(N + 1) / 2 * 2], prev_purposes[(N + 1) / 2 * 2];
#endif
  // Each validator's SLH-DSA-SHA2-128s identity key (docs/keys-and-identity.md), from the description's
  // identity section, and whether it has one (`identity_keys` 1). They sign each term's end, and a term that opens with
  // a deprecated scheme needs more than two thirds of the weight under them. Last, as `configuration`: 32-byte rows and
  // two 8-byte words, so the size grows by a multiple of 16.
  uint8_t slh_identity[N][IDENTITY_KEY_BYTES];
  uint64_t identity_keys, identity_pad;
};
// The statement a hot-key grant signs (hot_key.cuh).
constexpr uint32_t HOT_STATEMENT_BYTES = 32 + 32 + 4 + 32 + 8;
// Signed vote statements: v1 (Falcon, with its regime) and v2 (hot key).
constexpr uint32_t VOTE_V1_BYTES = 156, VOTE_V2_BYTES = 180;
// Certificates this validator has checked (certificates.cuh): the keys of
// the newest CACHE_ENTRIES, in device memory only, never journaled and never
// read from a saved copy (cleared at every start). The count is allocation:
// a certificate that has dropped out is simply checked again.
constexpr uint32_t CACHE_ENTRIES = 16;
struct CertificateCache {
  uint8_t keys[CACHE_ENTRIES][32];
  uint32_t count, next, pad[2];
  uint64_t hits, misses;
};
TC_FN void cache_clear(CertificateCache& c) {
  for (auto& k : c.keys) for (auto& b : k) b = 0;
  c.count = c.next = c.pad[0] = c.pad[1] = 0; c.hits = c.misses = 0;
}
struct CryptoScratch {
  CertificateCache cache; // first, so the structure grows by its size (a multiple of 16)
  // Single signatures checked on the lanes of a check job (certificates.cuh,
  // vote_cache_enable): consulted only where enabled, by an actor at start.
  CertificateCache votes;
  crypto::falcon::VerifyScratch verify;
  crypto::falcon::SignScratch sign;
  crypto::ed25519::ExpandedScratch expanded;
  crypto::ed25519::VerifyScratch ed;
  uint8_t message[VOTE_V2_BYTES + 160]; // a checkpoint statement (324 bytes) is the longest
};
// What the Ed25519 scratches and the longer message add to this structure (it
// held 152 bytes after the Falcon scratches before) is a multiple of 16.
static_assert(sizeof(CertificateCache) % 16 == 0 &&
              (sizeof(CryptoScratch) - 2 * sizeof(CertificateCache) - sizeof(crypto::falcon::VerifyScratch) - sizeof(crypto::falcon::SignScratch) - 152) % 16 == 0,
              "crypto scratch grows by a multiple of 16");
// ---- Which key signs a statement: a function of the chain (spec 2.12, 4.6) ----------
// The fallback review's finding 11: a switch view fixed when a validator learned
// that the sunset's node b_s committed differs between validators that learned
// it at different times. The scheme of a statement is its node's instead:
// Falcon if and only if b_s is that node or an ancestor of it. A vote, a
// proposal and a certificate name their node; a timeout or a new-view report
// names the node of the certificate it carries (report_statement), so it
// follows that certificate's node, and a TC may hold both kinds. Every holder
// of a node holds its ancestry, so all of them answer the same.
// SCHEME_UNKNOWN: the holder does not hold the node. It votes on no such node
// and acts on no certificate of one until it holds it (find, after the check,
// in every rule); until then a signature is checked by its form, and every
// signature of one certificate must have the same form (certificate_verdict).
// SCHEME_OF_NODE, as an argument: look the node up.
enum VoteScheme : uint32_t { FAST_KEY = 0, FALCON_ROOT = 1, SCHEME_UNKNOWN = 2, SCHEME_OF_NODE = 3 };
template<uint32_t N> TC_FN const Node* chain_node(const Committee<N>& c, const uint8_t id[32]) {
  const uint32_t count = *c.chain_count;
  for (uint32_t i = 0; i < count; ++i) {
    const Node* n = reinterpret_cast<const Node*>(c.chain + uint64_t(i) * c.chain_stride);
    if (equal(n->id, id, 32)) return n;
  }
  return nullptr;
}
template<uint32_t N>
static __device__ __noinline__ uint32_t node_scheme(const Committee<N>& c, const uint8_t id[32]) {
  if (c.falcon_votes) return FALCON_ROOT;          // halted, stopped, or a Falcon-only regime
  if (!c.chain || !c.chain_count) return FAST_KEY; // no chain bound: the hot keys
  const Node* at = chain_node(c, id);
  if (!at) return SCHEME_UNKNOWN;
  for (uint32_t step = 0; step <= *c.chain_count; ++step) {
    if (at->sunset) return FALCON_ROOT;            // b_s is this node or an ancestor of it
    if (!at->view) break;                          // genesis
    const Node* parent = chain_node(c, at->parent);
    if (!parent) break;                            // the oldest node the tree keeps
    at = parent;
  }
  // Below the oldest node kept: b_s is there exactly when the committed chain
  // holds it and the tree has let it go (pruning keeps only that chain).
  return c.sunset_committed && !chain_node(c, c.sunset) ? FALCON_ROOT : FAST_KEY;
}
// The check a signature gets under `scheme`: for a node not held, its form.
TC_FN uint32_t checked_scheme(uint32_t scheme, uint32_t length) {
  return scheme == SCHEME_UNKNOWN ? (length == 64 ? FAST_KEY : FALCON_ROOT) : scheme;
}
// Whether this holder signs a statement on node `id` with its Falcon root. A
// node it does not hold (a timeout naming a certificate it adopted from a TC
// before fetching its node): Falcon once its committed chain holds b_s.
template<uint32_t N> TC_FN bool signs_falcon(const Committee<N>& c, const uint8_t id[32]) {
  const uint32_t scheme = node_scheme(c, id);
  return scheme == FALCON_ROOT || (scheme == SCHEME_UNKNOWN && c.sunset_committed);
}
TC_FN void copy32(uint8_t* out, const uint8_t* in) {
  for (unsigned i = 0; i < 32; ++i) out[i] = in[i];
}
TC_FN bool zero32(const uint8_t* p) {
  uint8_t value = 0; for (unsigned i = 0; i < 32; ++i) value |= p[i]; return !value;
}
TC_FN bool same(const Statement& a, const Statement& b) {
  return a.market == b.market && a.phase == b.phase && a.view == b.view &&
         equal(a.node, b.node, 32) && equal(a.justify, b.justify, 32);
}
TC_FN Statement statement(uint32_t market, Phase phase, uint64_t view, const uint8_t* node = nullptr) {
  Statement s = {}; s.market = market; s.phase = phase; s.view = view;
  if (node) copy32(s.node, node);
  return s;
}
TC_FN bool valid_statement(const Statement& s) {
  if (!s.view || s.phase < PREPARE || s.phase > PROPOSE) return false;
  // Votes name a node and no certificate. A timeout, a new-view report and a
  // proposal name a node and the certificate it was justified by (a timeout:
  // the signer's highest prepare certificate, spec 4.1, A1).
  if (s.phase <= COMMIT && !zero32(s.justify)) return false;
  return !zero32(s.node);
}
// The fields both versions share, after a 32-byte domain: genesis, market,
// phase, view, node, justify, signer (148 bytes).
TC_FN void encode_statement_fields(uint8_t* out, const uint8_t domain[32], const uint8_t genesis[32],
                                   const Statement& s, uint32_t signer) {
  copy32(out, domain); copy32(out+32, genesis);
  auth::write32(out+64, s.market); auth::write32(out+68, s.phase); auth::write64(out+72, s.view);
  copy32(out+80, s.node); copy32(out+112, s.justify); auth::write32(out+144, signer);
}
// v1, a Falcon root's vote: the shared fields, then the regime (156 bytes).
TC_FN void encode_statement(uint8_t* out, const uint8_t genesis[32], const Statement& s, uint32_t signer,
                            uint64_t regime) {
  const uint8_t domain[32] = "amoeba/tensor/vote/v1";
  encode_statement_fields(out, domain, genesis, s, signer); auth::write64(out+148, regime);
}
TC_FN void certificate_id(const uint8_t genesis[32], const Statement& s, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/certificate/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, genesis, 32);
  hash_u32(h, s.market); hash_u32(h, s.phase); hash_u64(h, s.view);
  sha_update(&h, s.node, 32); sha_update(&h, s.justify, 32); sha_final(&h, out);
}

// Genesis is explicit setup, not an on-chain stake or account-registration path.
// One identity commits the fixed roots, committee order/keys/weights and network
// identifier. Checked sums never approximate or wrap the >2/3 threshold.
// Hot-key grants sign this identity (the configuration's, kept in
// `configuration`), so they are accepted after it (accept_hot_grants); a new
// identity clears them. A chain's genesis id then also commits to the grants:
// bind_grants (hot_key.cuh), run by runtime::genesis once all are accepted.
// `deprecation`: the description's deprecation section (runtime/genesis.cuh: a u32 set per market, `deprecation_bytes`
// bytes), or null: none (docs/keys-and-identity.md).
template<uint32_t R, uint32_t N>
static __device__ __noinline__ bool configure(auth::Genesis<R>& accounts, Committee<N>& c,
                                             const uint8_t network[32], CryptoScratch& scratch,
                                             const uint8_t* deprecation = nullptr, uint32_t deprecation_bytes = 0,
                                             const uint8_t* identity = nullptr) {
  static_assert(R && N, "nonempty genesis configuration");
  // The validators' identity keys (docs/keys-and-identity.md): each 32 bytes, none all zero, no two equal.
  c.identity_keys = identity ? 1 : 0; c.identity_pad = 0;
  for (unsigned i = 0; i < N; ++i) {
    uint8_t any = 0;
    for (unsigned j = 0; j < IDENTITY_KEY_BYTES; ++j) {
      c.slh_identity[i][j] = identity ? identity[i * IDENTITY_KEY_BYTES + j] : 0;
      any |= c.slh_identity[i][j];
    }
    if (identity && !any) return false;
    for (unsigned k = 0; identity && k < i; ++k) if (equal(c.slh_identity[i], c.slh_identity[k], IDENTITY_KEY_BYTES)) return false;
  }
  c.total = c.quorum = 0;
  for (unsigned i = 0; i < N; ++i) {
    for (unsigned j = 0; j < 32; ++j) c.hot[i][j] = c.grant_ids[i][j] = 0;
    c.hot_purposes[i] = 0;
  }
  c.regime = 0; c.falcon_votes = c.sunset_committed = 0; c.base_view = 0;
  c.chain = nullptr; c.chain_count = nullptr; c.chain_stride = 0;
  for (unsigned j = 0; j < 32; ++j) c.base[j] = c.sunset[j] = 0;
  for (unsigned i = 0; i < N; ++i) {
    if (!c.weights[i] || c.weights[i] > UINT64_MAX - c.total) return false;
    if (c.keys[i][0] != 9 || crypto::falcon::modq_decode(scratch.verify.key, 9, c.keys[i]+1, 896) != 896) return false;
    for (unsigned j = 0; j < i; ++j) if (equal(c.keys[i], c.keys[j], 897)) return false;
    c.total += c.weights[i];
  }
  // An account slot is a Falcon-512 key, or all zero: keyless, a slot that opens on the chain (an OPEN installs
  // its key; docs/keys-and-identity.md). Its zero bytes are hashed into the identity like a key.
  for (unsigned i = 0; i < R; ++i) {
    uint8_t any = 0;
    for (unsigned j = 0; j < 897; ++j) any |= accounts.keys[i][j];
    if (any && (accounts.keys[i][0] != 9 ||
                crypto::falcon::modq_decode(scratch.verify.key, 9, accounts.keys[i]+1, 896) != 896)) return false;
  }
  c.quorum = c.total - (c.total - 1) / 3;
  const uint8_t domain[32] = "amoeba/tensor/genesis/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, network, 32);
  hash_u32(h, R);
  for (unsigned i = 0; i < R; ++i) sha_update(&h, accounts.keys[i], 897);
  hash_u32(h, N);
  for (unsigned i = 0; i < N; ++i) { sha_update(&h, c.keys[i], 897); hash_u64(h, c.weights[i]); }
  // The roots' SLH-DSA halves (docs/keys-and-identity.md), after the committee, only when one is not all zero:
  // every Falcon-only configuration keeps its identity (and its genesis id).
  uint8_t paired = 0;
  for (unsigned i = 0; i < R; ++i) for (unsigned j = 0; j < auth::SLH_KEY_BYTES; ++j) paired |= accounts.slh[i][j];
  if (paired) for (unsigned i = 0; i < R; ++i) sha_update(&h, accounts.slh[i], auth::SLH_KEY_BYTES);
  // The markets' deprecated schemes (docs/keys-and-identity.md), after them, only when the description
  // has the section (never all zero): every configuration without one keeps its identity.
  if (deprecation) { hash_u32(h, deprecation_bytes); sha_update(&h, deprecation, deprecation_bytes); }
  // The validators' identity keys, last, only when the description has them: every configuration without them keeps its
  // identity. A 32-byte domain first, so no other section's bytes can read as them.
  if (identity) {
    const uint8_t identity_domain[32] = "amoeba/tensor/validator-slh/v1";
    sha_update(&h, identity_domain, 32);
    for (unsigned i = 0; i < N; ++i) sha_update(&h, c.slh_identity[i], IDENTITY_KEY_BYTES);
  }
  sha_final(&h, c.genesis); copy32(accounts.id, c.genesis); copy32(c.configuration, c.genesis);
  return true;
}
} // namespace tc::consensus
