// Part of core_b_live_sink.cu, included only from there, in order (at file scope).
// Holds: tc_live_sink_root_leaves, tc_live_sink_end_fields, tc_live_sink_activate_transfer and
// tc_live_sink_check_opening (a new term's opening checked on the card).

// The three kernels exist in every build (build-sparse-arrival.sh names them as entries); without the service
// opening they do nothing (and the sink holds nothing for a check).
// sha256 of every account slot's Falcon key (the genesis keys, and those an OPEN installed), one a thread.
extern "C" __global__ void tc_live_sink_root_leaves(uint8_t* leaves) {
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  const auto& g = actor_genesis(validator);
  const auto& s = live_committed(validator);
  for (uint64_t a = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; a < runtime::ROOTS; a += uint64_t(gridDim.x) * blockDim.x) {
    // An OPEN (or OPEN_PAIR) or a ROOT_CHANGE of this term put its key outside the genesis bytes (auth.cuh root_key):
    // the slot's key is the one the committed state names; a keyless slot's genesis bytes (all zero) otherwise. A
    // paired root's leaf also takes its SLH-DSA half: sha256(key || SLH key) (docs/keys-and-identity.md), so a
    // chain of Falcon-only roots keeps its digest.
    const uint8_t* moved = s.roots[a].opened ? auth::root_key(s, g, uint32_t(a)) : nullptr;
    const uint8_t* slh = auth::root_slh(s, g, uint32_t(a));
    Sha256 h; sha_init(&h); sha_update(&h, moved ? moved : g.keys[a], crypto::falcon::PUBLIC_BYTES);
    if (slh) sha_update(&h, slh, auth::SLH_KEY_BYTES);
    sha_final(&h, leaves + 32 * a);
  }
#endif
}
// The term-end statement's fields of this validator's committed state (after tc_live_sink_root_leaves):
// out (FIELDS_BYTES): [ok u32, rows u32, end position u64, end node 32, export hash 32, root-keys digest 32,
// chain id 32, next validator set 32, the next term's deprecated set u32, 12 zero bytes]. `next`: the next term's
// committee as its host was given it (term_end::NEXT_BYTES: rows, identity flag and keys; null: this committee, no
// change); the others' quorum decides whether they are the next set. `add`: the deprecation this validator's operator
// asks for (bit 1 << scheme id: 0x02 Ed25519, 0x04 Falcon). The next term's set is the state's with `add`, one way,
// and is what the export hash binds; it takes a scheme this market has not deprecated only when this committee has
// identity keys, whose quorum must then sign the end (tc_live_sink_check_opening). Otherwise the state's own set is
// signed and the host sees the difference in the last word. ok 0: no range executed, or a book no state holds.
static __device__ void write_end_fields(const uint8_t* leaves, uint64_t* pairs, const uint8_t* next,
                                                   uint32_t add, uint8_t* out
#if TC_CAN_ACTIVATE_TRANSFER
                                                   ,const activation::Input* activate=nullptr
#endif
#if TC_RELIST
                                                   ,const relist::Record* next_contract=nullptr
#endif
                                                   ) {
  if (blockIdx.x || threadIdx.x) return;
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  for (uint32_t i = 0; i < term_end::FIELDS_BYTES; ++i) out[i] = 0;
  const auto& s = live_committed(validator);
  const auto& g = actor_genesis(validator);
  auth::write32(out + 4, local.rows);
  if (!local.rows) return;
#if TC_RELIST
  if (next_contract && !relist::may_open(s, *next_contract)) return;
#endif
  const auto& row = local.results[local.rows - 1];
  const uint8_t* chain = auth::signing_chain(g.id);  // the chain id the next term's opening carries
  uint32_t deprecated = s.deprecated;
  if (!(add & ~auth::DEPRECATED_SCHEMES) && (committee.identity_keys || !(add & ~deprecated))) deprecated |= add;
  if (!term_end::opening_digest(s, g, chain, pairs, out + 48, deprecated
#if TC_CAN_ACTIVATE_TRANSFER
                                ,activate
#endif
#if TC_RELIST
                                ,next_contract
#endif
                                )) return;
  term_end::roots_digest(leaves, out + 80);
  term_end::validator_set(next, out + 144);
  auth::write32(out + 176, deprecated);
  auth::write64(out + 8, row.ordered); copy32(out + 16, row.node); copy32(out + 112, chain);
  auth::write32(out, 1);
#else
  for (uint32_t i = 0; i < 192; ++i) out[i] = 0;
#endif
}
extern "C" __global__ void tc_live_sink_end_fields(const uint8_t* leaves,uint64_t* pairs,const uint8_t* next,
                                                   uint32_t add,uint8_t* out) {
  write_end_fields(leaves,pairs,next,add,out);
}
#if TC_RELIST
extern "C" __global__ void tc_live_sink_relist_end_fields(const uint8_t* leaves, uint64_t* pairs, const uint8_t* next,
    uint32_t add, uint8_t* out, const relist::Record* contract) {
  if (!contract) { if (!blockIdx.x && !threadIdx.x) auth::write32(out, 0); return; }
  write_end_fields(leaves, pairs, next, add, out,
#if TC_CAN_ACTIVATE_TRANSFER
                   nullptr,
#endif
                   contract);
}
#endif
#if TC_CAN_ACTIVATE_TRANSFER && !TC_MARKET_TRANSFER
extern "C" __global__ void tc_live_sink_activate_transfer(const uint8_t* leaves,uint64_t* pairs,const uint8_t* next,
    uint32_t add,uint8_t* out,const uint8_t* group,uint64_t size,const uint8_t* proofs,uint64_t bytes) {
  activation::Input input{group,size,proofs,bytes};
  write_end_fields(leaves,pairs,next,add,out,&input);
}
#endif
#if TC_CAN_ACTIVATE_TRANSFER && TC_MARKET_TRANSFER
// The term-end fields of an activated chain whose successor opening takes the approved registry G' (`group`, `size`
// bytes): tc_live_sink_end_fields with activation::upgrade's section (ok 0 when G' is no valid upgrade of this
// chain's registry; docs/markets.md).
extern "C" __global__ void tc_live_sink_upgrade_transfer(const uint8_t* leaves,uint64_t* pairs,const uint8_t* next,
    uint32_t add,uint8_t* out,const uint8_t* group,uint64_t size) {
  activation::Input input{group,size,nullptr,0};
  write_end_fields(leaves,pairs,next,add,out,&input);
}
#endif
#if TC_SPOT_TERMINAL
// The spot chain's terminal term end (the unified contract 16.2): the end fields of
// tc_live_sink_end_fields, then the export hash (bytes 48..80) replaced by the adoption digest A of this state
// (term_end::adoption_digest, 16.4) over the chain id, this term's genesis, the end position and the deprecated set
// those fields name, with the spot-form next opening they held as the record's export hash. ok 0 when either digest
// finds no state's book. No later spot opening can equal A (its domain is opening/s1): the chain's spot terms end here.
extern "C" __global__ void tc_live_sink_end_terminal(const uint8_t* leaves,uint64_t* pairs,const uint8_t* next,
                                                     uint32_t add,uint8_t* out) {
  write_end_fields(leaves,pairs,next,add,out);
  if (blockIdx.x || threadIdx.x || !auth::read32(out)) return;
  const auto& s = live_committed(validator);
  const auto& g = actor_genesis(validator);
  uint8_t spot_hash[32], chain[32];
  for (uint32_t i = 0; i < 32; ++i) { spot_hash[i] = out[48 + i]; chain[i] = out[112 + i]; }
  auth::write32(out, 0);
  if (!term_end::adoption_digest(s, g, chain, committee.genesis, auth::read64(out + 8), spot_hash,
                                 auth::read32(out + 176), out + 48)) return;
  auth::write32(out, 1);
}
#endif
#if TC_UNIFIED
// An adoption term's record (contract 16.4), handed by the driver after tc_live_sink_init and before the opening
// check when its manifest carries one: `bytes` must be RECORD_BYTES with one predecessor. out[0]: 0 loaded, 14 not
// (a record of another form, or a check that already ran). The opening check then wraps the opening's digest with it
// and checks it against the opening and the proof (reason 14).
__device__ uint8_t adoption_record[tc::adoption::RECORD_BYTES];
__device__ uint32_t adoption_loaded;
extern "C" __global__ void tc_live_sink_adoption(const uint8_t* record, uint64_t bytes, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 14;
  tc::adoption::Record r{};
  if (opening_checked || local.error != OPENING_UNCHECKED || local.rows || adoption_loaded ||
      !tc::adoption::read_record(record, bytes, r)) return;
  for (uint32_t i = 0; i < tc::adoption::RECORD_BYTES; ++i) adoption_record[i] = record[i];
  adoption_loaded = 1;
  out[0] = 0;
}
#endif
// The opening check (after tc_live_sink_init and tc_live_sink_root_leaves, before anything executes). `proof`
// (host bytes, checked here, trusted for nothing): term u64; for a term that carries a chain, then the previous
// genesis id, the previous configuration's identity, the previous committee (N x (Falcon key 897, weight u64), as
// its configuration holds them), the end position u64, the end node, the export hash, the root-keys digest, the
// next validator set, the previous term's N hot-key grants (as in its authority), a signature count u32 and that
// many [signer u32, Ed25519 signature 64] in increasing signer order. A chain's first term (its opening names no
// chain, or its own genesis as the chain) carries only the term and its network field must name no previous term. out: [reason (0: accepted),
// signed weight, quorum]. Accepted: local.error goes back to 0; refused: OPENING_REFUSED, and nothing executes.
extern "C" __global__ void tc_live_sink_check_opening(const uint8_t* proof, uint32_t length, const uint8_t* leaves,
                                                      uint64_t* pairs, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
#if defined(TC_TRAFFIC_ROOTS) && TC_SERVICE_OPENING
  namespace te = term_end;
  out[0] = 1; out[1] = 0; out[2] = committee.quorum;
  if (opening_checked || local.error != OPENING_UNCHECKED || local.rows || !proof || length < 8) return;
  const auto& s = live_committed(validator);
  const auto& g = actor_genesis(validator);
  uint8_t opening[32], roots[32], expected[32], zero[32] = {};
  uint32_t reason = 0;
  const uint64_t term = auth::read64(proof);
  // A chain's first term: its opening names no chain, or (genesis.py: term 1's manifest chain_id) its own genesis.
  // Its opening hash (genesis.py) names no chain either: zeros in the chain field.
  bool first = true;
  for (uint32_t i = 0; i < 32; ++i) first = first && !opening_chain_field[i];
  first = first || equal(opening_chain_field, committee.genesis, 32);
#if TC_RELIST
  // For a successor, the predecessor's signed opening digest selects the phase.
  if (first && s.settle.relist_week && (s.settle.relist_week != 1 || s.settle.record.phase != settle::PHASE_OPEN))
    reason = 3;
#endif
#if TC_MARKET_TRANSFER
  if (first) reason = 3;  // the permanent chain must already have a certified predecessor
#endif
  if (!te::opening_digest(s, g, first ? zero : opening_chain_field, pairs, opening, s.deprecated)) reason = 2;
#if TC_UNIFIED
  // An adoption term (contract 16.4): its opening hash is the digest wrapped with the record it was handed. It
  // continues the predecessor's chain, so it is never a chain's first term (3); the record's fields are checked below,
  // where the proof is read (14).
  tc::adoption::Record adopted{};
  if (adoption_loaded) {
    if (!tc::adoption::read_record(adoption_record, tc::adoption::RECORD_BYTES, adopted)) reason = 14;
    else if (first) reason = 3;
    else if (!reason) {
      uint8_t plain[32];
      for (uint32_t i = 0; i < 32; ++i) plain[i] = opening[i];
      tc::adoption::wrap(plain, adoption_record, opening);
    }
  }
#endif
  te::roots_digest(leaves, roots);
  if (!reason && first) {
    // A chain's first term: its genesis is the chain's definition; it must not claim a previous term. Its proof is
    // the term, then the chain's nonce when the network field took one (genesis.py: a new chain's random nonce): a
    // host's wrong nonce does not give the configuration's network field.
    if (length != 8 && length != 40) reason = 3;
    else {
      te::network_of(MARKET, term, zero, 0, zero, opening, expected, length == 40 ? proof + 8 : nullptr);
      if (!equal(expected, config_network, 32)) reason = 4;
    }
  } else if (!reason) {
    const uint64_t grants = uint64_t(N) * HOT_GRANT_BYTES;
    if (length < te::PROOF_HEAD + grants + 4) { reason = 3; goto done; }
    const uint8_t* prev_genesis = proof + 8;
    const uint8_t* prev_config = proof + 40;
    const uint8_t* prev_set = proof + 72;
    const uint8_t* at = prev_set + te::SET_BYTES;
    const uint64_t position = auth::read64(at);
    const uint8_t* node = at + 8;
    const uint8_t* signed_opening = at + 40;
    const uint8_t* signed_roots = at + 72;
    const uint8_t* signed_next = at + 104;
    const uint32_t count = auth::read32(proof + te::PROOF_HEAD + grants);
    const uint8_t* entries = proof + te::PROOF_HEAD + grants + 4;
    const uint64_t signed_end = te::PROOF_HEAD + grants + 4 + 68ull * count;
    if (count > N || length < signed_end) { reason = 3; goto done; }
    // The SLH trailer (docs/keys-and-identity.md), when the proof has one: its exact length.
    const uint8_t slh_mark[8] = {'S','L','H','S','I','G','S','1'};
    const uint8_t* trailer = length > signed_end ? proof + signed_end : nullptr;
    uint32_t slh_count = 0;
    if (trailer) {
      if (length < signed_end + te::SLH_TRAILER_HEAD || !equal(trailer, slh_mark, 8)) { reason = 3; goto done; }
      slh_count = auth::read32(trailer + 8 + te::IDENTITIES_BYTES);
      if (slh_count > N || length != signed_end + te::SLH_TRAILER_HEAD + te::SLH_ENTRY_BYTES * slh_count) {
        reason = 3; goto done;
      }
    }
#if TC_UNIFIED
    // An adoption's record names this chain, the predecessor term the proof ends, its end position, this market and
    // roots, and the opening holds exactly the adopted section (contract 16.4).
    if (adoption_loaded && (!tc::adoption::record_matches(adopted, MARKET, runtime::ROOTS, opening_chain_field,
                                                          prev_genesis, position) ||
                            !tc::uni_term::adopted_section_ok(s.market, MARKET))) { reason = 14; goto done; }
#endif
    // What was signed is what this sink loaded and was given (the opening and the root keys), and what its
    // own genesis commits to (the network field: the previous genesis, the end anchor and this opening).
    if (!equal(signed_opening, opening, 32)) { reason = 5; goto done; }
    if (!equal(signed_roots, roots, 32)) { reason = 6; goto done; }
    // This genesis's committee is the one the previous term's quorum handed over (a fresh key admitted by it).
    te::validator_set(nullptr, expected);
    if (!equal(signed_next, expected, 32)) { reason = 10; goto done; }
    te::network_of(MARKET, term, prev_genesis, position, node, opening, expected);
    if (!equal(expected, config_network, 32)) { reason = 4; goto done; }
    // The previous term's hot keys: its grants, each signed by the previous committee's validator key over the
    // previous configuration, and together making the previous genesis id (runtime::genesis's own checks).
    te::previous = committee;
    te::previous.total = 0;
    for (uint32_t i = 0; i < N; ++i) {
      const uint8_t* row = prev_set + uint64_t(i) * (crypto::falcon::PUBLIC_BYTES + 8);
      for (uint32_t b = 0; b < crypto::falcon::PUBLIC_BYTES; ++b) te::previous.keys[i][b] = row[b];
      te::previous.weights[i] = auth::read64(row + crypto::falcon::PUBLIC_BYTES);
      if (!te::previous.weights[i] || te::previous.weights[i] > UINT64_MAX - te::previous.total) { reason = 7; goto done; }
      te::previous.total += te::previous.weights[i];
    }
    te::previous.quorum = te::previous.total - (te::previous.total - 1) / 3;
    copy32(te::previous.configuration, prev_config);
    if (!accept_hot_grants(te::previous, proof + te::PROOF_HEAD, crypto_work, hot, grant) || !bind_grants(te::previous) ||
        !equal(te::previous.genesis, prev_genesis, 32)) { reason = 7; goto done; }
    uint8_t m[te::MESSAGE_BYTES];
    te::message(m, opening_chain_field, prev_genesis, position, node, opening, roots, signed_next);
    uint64_t weight = 0;
    int last = -1;
    for (uint32_t e = 0; e < count; ++e) {
      const uint8_t* entry = entries + 68ull * e;
      const uint32_t signer = auth::read32(entry);
      if (int(signer) <= last || signer >= N || !(te::previous.hot_purposes[signer] & HOT_RECEIPTS) ||
          !crypto::ed25519::verify_valid_key(te::previous.hot[signer], 32, m, te::MESSAGE_BYTES, entry + 4, 64,
                                             hot.verify)) { reason = 8; goto done; }
      last = int(signer);
      weight += te::previous.weights[signer];
    }
    out[1] = weight; out[2] = te::previous.quorum;
    if (weight < te::previous.quorum) { reason = 9; goto done; }
    // The SLH signatures over the same message, under the identity keys the trailer names for the ending committee,
    // checked like the hot-key ones: increasing signers, each a member, every one valid, the ending weights' quorum.
    if (trailer) {
      const uint8_t* keys = trailer + 8;
      const uint8_t* slh_entries = trailer + te::SLH_TRAILER_HEAD;
      uint64_t slh_weight = 0;
      int slh_last = -1;
      for (uint32_t e = 0; e < slh_count; ++e) {
        const uint8_t* entry = slh_entries + te::SLH_ENTRY_BYTES * e;
        const uint32_t signer = auth::read32(entry);
        if (int(signer) <= slh_last || signer >= N ||
            !crypto::slh_dsa::verify(keys + uint64_t(signer) * IDENTITY_KEY_BYTES, m, te::MESSAGE_BYTES,
                                     te::IDENTITY_CONTEXT, sizeof(te::IDENTITY_CONTEXT), entry + 4,
                                     crypto::slh_dsa::SIGNATURE_BYTES)) { reason = 11; goto done; }
        slh_last = int(signer);
        slh_weight += te::previous.weights[signer];
      }
      out[1] = slh_weight;
      if (slh_weight < te::previous.quorum) { reason = 12; goto done; }
    }
    // The switch (spec sections 6 and 7): after a chain's first term, an opening with a deprecated scheme needs the
    // ending committee's SLH signatures by more than two thirds of its weight; the hot keys alone are not enough.
    if (s.deprecated && !trailer) reason = 13;
  }
done:
  out[0] = reason;
  opening_checked = reason ? 2 : 1;
  local.error = reason ? OPENING_REFUSED : 0;
#else
  out[0] = 0; out[1] = 0; out[2] = 0;
#endif
}
