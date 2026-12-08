// Isolated fixed-term PREPARE and COMMIT traffic on the actual native UDP bridge.
// Four validators and an independent client share one test GPU. No Basic actor or economic state runs.
#define TC_CB_TERM_SHADOW_WIRE 1
#define TC_CB_TERM_SHADOW_BODY 1
#if TC_CB_100K_SCALE
#define TC_CB_SLIM_TERM_ORDERING 1
#endif
#include "core_b_term_body.cuh"
#include "core_b_term_frontier.cuh"
#include "core_b_term_verify.cuh"
#include "core_b_term_journal.cuh"
#include "../net/wire.cuh"

using namespace tc;
using namespace tc::consensus;
using namespace tc::consensus::coreb;

namespace {
#ifndef TC_SERVICE_MARKET
#define TC_SERVICE_MARKET 7  // service mode builds one pipeline per market
#endif
constexpr uint32_t N = 4, R = 4, CLIENT = N, PEERS = N + 1, IO = 4096;
__device__ uint32_t MARKET = TC_SERVICE_MARKET;
enum Work : uint32_t { FREE, QUEUED, VERIFYING, DONE };
struct TxEndpoint { tc_wire_attach wire; uint64_t produced, tail_seen; };
struct Endpoint : TxEndpoint {
  uint64_t taken;
  TermAnchor base;
  term_journal::Writer<N> wal;
  TermRange ranges[R]; term_body::Retained held[R]; TermOrderSeal seals[R]; uint8_t proposals[R][64];
  term_body::Tree tree; term_frontier::Table<N> frontiers; term_frontier::Path path;
  term_wire::VoteFrame vote; term_wire::ProposalFrame proposal; term_wire::ProofFrame<N> certificate;
  term_wire::ProofFrame<N> pending, saved_prepare;
  TermCommitIntent<N> commit_intent;
  uint64_t publish[R], verified_ns[3];
  uint64_t signed_masks[3]; uint32_t path_lengths[3];
  uint32_t state, generation, checked_generation, checked, seen, sent, issued, verified, error, early;
  uint32_t archived, released, bad_acks, restored; uint8_t archive_hash[32];
  uint8_t packet[transport::FRAGMENT_BYTES]; transport::Frame frame;
  CryptoScratch crypto;
};
__device__ Endpoint endpoints[PEERS];
__device__ Committee<N> members;
__device__ HotKey keys[N];
__device__ crypto::ed25519::fast::PrepareScratch tables;
__device__ TermVerifyBlock<N> verifier[PEERS];
__device__ term_body::Part batches[R];
__device__ uint32_t hosted_mask;
TC_FN bool hosted(uint32_t v) { return !hosted_mask || (hosted_mask & (1u << v)); }


TC_FN uint32_t vote_height(uint32_t v) { return v < 2 ? 4 : v == 2 ? 3 : 2; }

__device__ void sign(uint32_t owner, const TermAnchor& tip, TermPhase phase, uint8_t* sig) {
  auto& e = endpoints[owner]; const auto& key = keys[owner];
  term_vote_message(e.crypto.message, members, MARKET, owner, phase, tip);
  crypto::ed25519::sign_expanded(key.secret, key.public_key, e.crypto.message, TERM_VOTE_BYTES, sig, e.crypto.expanded);
}

// Like the live actor, the card chooses the out peer, writes the frame and
// matches the inbound transport source against the host-supplied UDP tuple.
__device__ bool send(uint32_t owner, uint32_t to, uint32_t size) {
  auto& e = endpoints[owner]; const auto& route = e.wire.peers[to]; uint8_t id[32]; uint32_t length;
  if (!(route.flags & TC_WIRE_PEER_PRESENT) || size > transport::FRAGMENT_BYTES) return false;
  transport::message_id(e.packet, size, id);
  return transport::encode(e.frame, e.packet, size, id, 0, owner + 1, to + 1, length) &&
         bridge::put(e.wire, e.produced, e.tail_seen, e.frame, length, 0, route.addr, route.port[0]);
}

__device__ void body(uint32_t v, uint32_t k, const uint8_t* root) {
  auto& e = batch::tc_wire[v][k];
  e.kind = batch::BODY_KEPT; e.count = 2; e.generation = 10 + k; e.pins = 0; e.state = batch::W_JOB;
  auto* b = e.data(); auth::write32(b, e.kind); auth::write32(b + 4, e.count);
  uint32_t off = batch::BODY_HEAD + 8 * e.count;
  for (uint32_t j = 0; j < e.count; ++j) {
    auth::write32(b + 8 + 4 * j, off); auth::write32(b + 16 + 4 * j, j);
    auth::write32(b + off, 3); b[off + 4] = 5 + k * 2 + j; b[off + 5] = 52; b[off + 6] = 17; off += 7;
  }
  e.total = off; copy32(e.id, root);
}

__device__ bool retain(uint32_t v, uint32_t index, const TermRange& range) {
  auto& e = endpoints[v];
  if (index >= R || !equal(range.orders, batches[index].root, 32)) return false;
  return term_body::acquire(members, MARKET, v, 1, e.path.anchors[index], range, &batches[index], nullptr, 1,
                            e.held[index], e.tree, e.crypto) &&
         term_body::seal(e.held[index], range, e.seals[index]);
}

__device__ bool check_proposal(uint32_t v, uint32_t from, const uint8_t* wire, uint32_t length) {
  auto& e = endpoints[v];
  const uint64_t term = v == CLIENT ? 1 : e.wal.stable.votes.installed;
  if (!term_wire::take_proposal(wire, length, from, members, MARKET, term, e.base, e.proposal, e.crypto) ||
      e.proposal.count > R) return false;
  const uint32_t at = e.proposal.count - 1;
  if (v == CLIENT) {
    // Learn the range ids from signed proposal bytes on the client socket.
    // The native proof verifier can then bind a certificate to that known path.
    term_frontier::Path seen;
    if (!term_frontier::path_from(members.genesis, MARKET, 1, e.base, e.proposal.path, e.proposal.count, seen)) return false;
    for (uint32_t j = 0; j < seen.count; ++j) {
      if ((e.seen & (1u << j)) && !term_same_anchor(e.path.anchors[j + 1], seen.anchors[j + 1])) return false;
      e.path.anchors[j + 1] = seen.anchors[j + 1]; e.seen |= 1u << j;
    }
    return true;
  }
  if (!term_same_anchor(e.proposal.header.target, e.path.anchors[at + 1])) return false;
  if (e.seen & (1u << at)) return true;
  if (!retain(v, at, e.proposal.path[at])) return false;
  for (uint32_t j = 0; j < 64; ++j) e.proposals[at][j] = e.proposal.signature[j];
  e.seen |= 1u << at;
  if (e.seen == (1u << R) - 1) {
    const uint32_t n = vote_height(v);
    TermPrepareIntent intent;
    if (!e.archived || !term_prepare_intent(members, MARKET, e.wal.stable.votes, e.ranges, e.seals, n,
                                             e.proposals[n - 1], intent, e.crypto) ||
        !term_journal::prepare(e.wal, intent)) return false;
  }
  return true;
}

TC_FN uint32_t certificate_index(TermPhase phase, const TermAnchor& tip, const Endpoint& e) {
  if (phase == TERM_PREPARE && term_same_anchor(tip, e.path.anchors[3])) return 0;
  if (phase == TERM_COMMIT && term_same_anchor(tip, e.path.anchors[2])) return 1;
  if (phase == TERM_COMMIT && term_same_anchor(tip, e.path.anchors[3])) return 2;
  return 3;
}

__device__ bool send_share(uint32_t v, TermPhase phase) {
  auto& e = endpoints[v]; auto& vote = e.vote;
  const auto& stable = e.wal.stable.votes;
  vote.signer = v;
  vote.header = {phase, phase == TERM_PREPARE ? stable.prepared : stable.locked};
  sign(v, vote.header.target, phase, vote.signature);
  wire::Writer w{e.packet, sizeof(e.packet), 0, true};
  if (!e.archived || !term_wire::put_vote<N>(w, members.genesis, MARKET, vote) || !send(v, 0, w.used)) return false;
  ++e.sent; return true;
}

__device__ bool advance_commit(uint32_t v) {
  auto& e = endpoints[v];
  if (v == CLIENT || !(e.verified & 1u) || e.wal.log.pending || (v == 2 && !e.restored)) return true;
  const auto& stable = e.wal.stable.votes;
  if (!stable.prepared.term) return true;
  const uint32_t at = !stable.locked.term ? (v < 2 ? 3 : 2) :
                      (v == 2 && stable.locked.position == e.path.anchors[2].position && (e.verified & 2u) ? 3 : 0);
  if (!at) return true;
  const uint32_t own = vote_height(v);
  if (at > own || !term_same_anchor(stable.prepared, e.path.anchors[own])) return false;
  for (uint32_t k = 0; k < own; ++k)
    if (!term_body::seal(e.held[k], e.ranges[k], e.seals[k])) return false;
  const auto& certified = e.saved_prepare.certificate;
  auto& projected = e.certificate.certificate; const uint32_t shift = 3 - at;
  if (certified.count + shift > TERM_PROOF_RANGES) return false;
  projected.votes = certified.votes; projected.count = certified.count + shift;
  for (uint32_t k = 0; k < shift; ++k) projected.path[k] = e.ranges[at + k];
  for (uint32_t k = 0; k < certified.count; ++k) projected.path[shift + k] = certified.path[k];
  for (uint32_t i = 0; i < N; ++i) if (projected.votes.signers & (uint64_t(1) << i))
    projected.signed_index[i] = shift + certified.signed_index[i];
  return term_commit_intent(members, MARKET, stable, e.path.anchors[at], e.ranges + at, own - at,
                            projected, e.commit_intent, e.crypto) &&
         term_journal::commit(e.wal, e.commit_intent);
}

__device__ bool dispatch(uint32_t v, uint32_t from, const uint8_t* bytes, uint32_t len) {
  auto& e = endpoints[v];
  if (len < term_wire::HEADER_BYTES) return false;
  const uint8_t domain[16] = "TC/term-wire/v1";
  if (!equal(bytes, domain, 16) || !term_fixed_authority(members) ||
      (v != CLIENT && (!e.wal.stable.votes.installed || e.wal.stable.votes.installed != e.wal.stable.votes.promised))) return false;
  switch (auth::read32(bytes + 52)) {
    case term_wire::PROPOSAL: return check_proposal(v, from, bytes, len);
    case term_wire::VOTE: {
      if (v || !term_frontier::receive(e.frontiers, members, e.path, from, bytes, len, e.vote, e.crypto)) return false;
      const auto phase = e.vote.header.phase;
      if (!term_frontier::highest(e.frontiers, members, e.path, phase, e.certificate)) return true;
      const uint32_t index = certificate_index(phase, e.certificate.header.target, e);
      if (index >= 3 || (e.issued & (1u << index))) return true;
      wire::Writer out{e.packet, sizeof(e.packet), 0, true};
      if (!term_wire::put_proof(out, members.genesis, MARKET, e.certificate)) return false;
      for (uint32_t to = 0; to < PEERS; ++to) if (!send(v, to, out.used)) return false;
      e.issued |= 1u << index;
      return true;
    }
    case term_wire::CERTIFICATE: {
      if (from || atomicAdd(&e.state, 0u) != FREE ||
          !term_wire::read_proof(bytes, len, members.genesis, MARKET, e.pending.header, e.pending.certificate)) return false;
      const uint32_t index = certificate_index(e.pending.header.phase, e.pending.header.target, e);
      if (index >= 3) return false;
      if (e.verified & (1u << index)) return true;
      ++e.generation; __threadfence(); atomicExch(&e.state, QUEUED); return true;
    }
  }
  return false;
}
}

// Separate-process bootstrap. Each validator derives only its own key. The
// client receives only public members. The public roster names this test chain.
extern "C" __global__ void tc_term_bridge_local_key(uint32_t v, const uint8_t* seed, uint8_t* public_key) {
  if (blockIdx.x || threadIdx.x || v >= PEERS || hosted_mask) return;
  hosted_mask = 1u << v;
  if (v < N) {
    crypto::ed25519::keypair(seed, keys[v].secret, keys[v].public_key, endpoints[v].crypto.expanded);
    copy32(public_key, keys[v].public_key);
  } else for (uint32_t j = 0; j < 32; ++j) public_key[j] = 0;
}
extern "C" __global__ void tc_term_bridge_local_committee(const uint8_t* public_keys) {
  if (blockIdx.x || threadIdx.x || !hosted_mask) return;
  const uint8_t domain[32] = "TC/test-term-process-genesis/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); hash_u32(h, MARKET);
  for (uint32_t v = 0; v < N; ++v) {
    const auto* public_key = public_keys + 32*v; hash_u32(h, v); hash_u64(h, 1); sha_update(&h, public_key, 32);
    copy32(members.hot[v], public_key);
    if ((hosted(v) && !equal(keys[v].public_key, public_key, 32)) ||
        !crypto::ed25519::fast::prepare<2>(public_key, members.hot_tables[v], tables)) {
      for (uint32_t who = 0; who < PEERS; ++who) if (hosted(who)) endpoints[who].error = 18;
    }
  }
  sha_final(&h, members.genesis);
}

extern "C" __global__ void tc_term_bridge_init(const tc_wire_attach* links, const uint8_t* roots) {
  parallel::GridGroup g{nullptr};
  if (!g.rank()) {
    if (!hosted_mask) members.genesis[0] = 19;
    members.total = 4; members.quorum = 3;
    if (hosted(CLIENT)) {
      auto& client = endpoints[CLIENT]; client.wire = links[CLIENT]; client.base.id[0] = 77; client.base.position = 8;
      client.path.anchors[0] = client.base;
    }
    for (uint32_t i = 0; i < N; ++i) {
      members.weights[i] = 1; members.hot_purposes[i] = HOT_VOTES; members.grant_ids[i][0] = 10 + i;
      if (!hosted(i)) continue;
      auto& e = endpoints[i]; e.wire = links[i]; e.base = {}; e.base.id[0] = 77; e.base.position = 8;
      if (!hosted_mask) {
        auto& key = keys[i]; uint8_t seed[32] = {uint8_t(101 + i)};
        crypto::ed25519::keypair(seed, key.secret, key.public_key, e.crypto.expanded); copy32(members.hot[i], key.public_key);
        if (!crypto::ed25519::fast::prepare<2>(key.public_key, members.hot_tables[i], tables)) e.error = 1;
      }
      journal::Identity identity{}; copy32(identity.genesis, members.genesis); identity.validator = i; identity.market = MARKET;
      term_journal::init(e.wal, identity, e.base); term_frontier::begin(e.frontiers, members, MARKET, 1);
      TermAnchor cursor = e.base;
      for (uint32_t k = 0; k < R; ++k) {
        auto& range = e.ranges[k]; range.term = 1; range.begin = cursor.position; range.end = cursor.position + 2;
        copy32(range.parent, cursor.id); copy32(range.orders, roots + 32 * k);
        if (!term_range_anchor(members.genesis, MARKET, cursor, range, cursor)) e.error = 2;
        body(i, k, range.orders);
      }
      if (!term_frontier::path_from(members.genesis, MARKET, 1, e.base, e.ranges, R, e.path)) e.error = 3;
    }
  }
  g.sync();
  for (uint32_t v = 0; v < N; ++v) if (hosted(v)) for (uint32_t k = 0; k < R; ++k) {
    auto& entry = batch::tc_wire[v][k]; auto& job = batch::tc_batch;
    if (!g.rank()) { job.wire = &entry; job.wire_bad = job.wire_bytes = 0; }
    g.sync(); batch::run_verify<int>(g);
    if (!g.rank()) {
      if (job.wire_bad || !equal(job.wire_root, entry.id, 32)) endpoints[v].error = 4;
      else {
        entry.state = batch::W_HELD; entry.admitted = entry.count; entry.kept_bytes = job.wire_bytes; copy32(entry.root, entry.id);
        auto& part = batches[k]; part.admitted = part.count = entry.count; part.bytes = entry.kept_bytes; copy32(part.root, entry.root);
      }
    }
    g.sync();
  }
}

// Export only opaque, verifiably identified body bytes to the storage helper.
extern "C" __global__ void tc_term_bridge_archive(uint32_t v, uint8_t* out) {
  if (blockIdx.x || threadIdx.x || v >= N || !hosted(v)) return;
  auto& e = endpoints[v];
  wire::Writer w{out + 4, IO - 4 - 32, 0, true}; const uint8_t domain[32] = "TC/test-term-body-archive/v1";
  w.bytes(domain, 32); w.bytes(members.genesis, 32); w.u32(MARKET); w.u32(v); w.bytes(e.base.id, 32); w.u32(R);
  for (uint32_t k = 0; k < R; ++k) {
    const auto& entry = batch::tc_wire[v][k]; w.bytes(entry.root, 32); w.u32(entry.total); w.bytes(entry.data(), entry.total);
  }
  if (!w.ok) { e.error = 5; return; }
  transport::message_id(out + 4, w.used, e.archive_hash); copy32(out + 4 + w.used, e.archive_hash);
  auth::write32(out, w.used + 32);
}
extern "C" __global__ void tc_term_bridge_archive_ack(uint32_t v, const uint8_t* footer) {
  if (!blockIdx.x && !threadIdx.x && v < N && hosted(v)) endpoints[v].archived = equal(footer, endpoints[v].archive_hash, 32);
}

extern "C" __global__ void tc_term_bridge_offer() {
  if (blockIdx.x || threadIdx.x || !hosted(0)) return;
  auto& e = endpoints[0];
  const uint32_t order[R] = {2, 0, 3, 1};
  for (uint32_t k : order) {
    auto& p = e.proposal; p.count = k + 1; p.header = {TERM_PROPOSE, e.path.anchors[p.count]};
    for (uint32_t i = 0; i < p.count; ++i) p.path[i] = e.ranges[i];
    sign(0, p.header.target, TERM_PROPOSE, p.signature);
    wire::Writer w{e.packet, sizeof(e.packet), 0, true};
    if (!term_wire::put_proposal(w, members.genesis, MARKET, p)) { e.error = 6; return; }
    e.publish[k] = now_ns();
    for (uint32_t to = 0; to < PEERS; ++to) if (!send(0, to, w.used)) { e.error = 7; return; }
    ++e.early;
  }
}

extern "C" __global__ void tc_term_bridge_pump() {
  const uint32_t v = blockIdx.x; if (threadIdx.x || v >= PEERS || !hosted(v)) return;
  auto& e = endpoints[v];
  for (uint32_t i = 0; i < 20; ++i) {
    const auto* slot = bridge::peek(e.wire, 0, e.taken); if (!slot) break;
    const auto header = __ldcg(reinterpret_cast<const uint4*>(slot));
    const uint32_t len = header.x, source_addr = header.z, port = header.w & 0xffff;
    bool ok = false;
    if (len >= transport::FRAME_HEADER && len <= TC_WIRE_FRAME_MAX && !(header.y & 0xffff)) {
      bridge::copy(e.frame, slot, len); const uint32_t src = net::get32(e.frame.bytes + 26);
      if (src && src <= N) {
        const auto& peer = e.wire.peers[src - 1]; transport::Fragment f{};
        if ((peer.flags & TC_WIRE_PEER_PRESENT) && peer.addr == source_addr && peer.src_port[0] == port &&
            transport::decode(e.frame, len, src, v + 1, f) && f.index == 0 && f.total == f.length) {
          if (f.total >= term_wire::HEADER_BYTES && auth::read32(f.payload + 52) == term_wire::CERTIFICATE &&
              atomicAdd(&e.state, 0u) != FREE) break; // retain the UDP ring slot until the proof worker returns
          uint8_t hash[32]; transport::message_id(f.payload, f.total, hash);
          // dispatch can send a reply using e.frame; stage full input first.
          uint8_t raw[transport::FRAGMENT_BYTES];
          if (equal(hash, f.id, 32)) {
            for (uint32_t j = 0; j < f.total; ++j) raw[j] = f.payload[j];
            ok = dispatch(v, src - 1, raw, f.total);
          }
        }
      }
    }
    bridge::take(e.wire, 0, e.taken);
    if (!ok) { e.error = 8; return; }
  }
  if (atomicAdd(&e.state, 0u) == DONE) {
    __threadfence();
    const auto& head = e.pending.header;
    const uint32_t index = certificate_index(head.phase, head.target, e);
    if (!e.checked || e.checked_generation != e.generation || !term_fixed_authority(members) || index >= 3 ||
        (v != CLIENT && e.wal.stable.votes.installed != e.wal.stable.votes.promised)) { e.error = 9; return; }
    const uint32_t bit = 1u << index;
    if (!(e.verified & bit)) {
      e.verified_ns[index] = now_ns();
      e.signed_masks[index] = e.pending.certificate.votes.signers; e.path_lengths[index] = e.pending.certificate.count;
      if (!index && v != CLIENT) e.saved_prepare = e.pending;
      e.verified |= bit;
    }
    atomicExch(&e.state, FREE);
  }
  if (!advance_commit(v)) { e.error = 10; return; }
  if (v != CLIENT && e.verified == 7 && !e.released && !e.wal.log.pending && e.wal.stable.votes.locked.term) {
    for (uint32_t k = 0; k < R; ++k) if (term_body::release(e.held[k])) ++e.released; else e.error = 11;
  }
}

extern "C" __global__ void tc_term_bridge_check() {
  const uint32_t v = blockIdx.x; if (v >= PEERS || !hosted(v)) return;
  auto& e = endpoints[v]; __shared__ uint32_t claim;
  if (!threadIdx.x) claim = atomicCAS(&e.state, QUEUED, VERIFYING) == QUEUED;
  __syncthreads(); if (!claim) return;
  __threadfence();
  const bool ok = term_verify_prefix_block(members, MARKET, e.pending.header.phase, e.pending.header.target,
                                           e.pending.certificate, verifier[v]);
  if (!threadIdx.x) { e.checked = ok; e.checked_generation = e.generation; __threadfence(); atomicExch(&e.state, DONE); }
}

extern "C" __global__ void tc_term_bridge_wal(uint32_t v, uint8_t* out) {
  if (blockIdx.x || threadIdx.x || v >= N || !hosted(v)) return;
  auto& e = endpoints[v]; auto& f = e.wal.log;
  auth::write32(out, 0); if (!f.pending) return;
  if (f.length > IO - 12) { e.error = 12; return; }
  auth::write32(out, f.length); auth::write64(out + 4, f.expected.sequence);
  for (uint32_t i = 0; i < f.length; ++i) out[12 + i] = f.bytes[i];
}

extern "C" __global__ void tc_term_bridge_ack(uint32_t v, const uint8_t* packed) {
  if (blockIdx.x || threadIdx.x || v >= N || !hosted(v)) return;
  auto& e = endpoints[v]; journal::Ack ack{}; ack.sequence = auth::read64(packed); copy32(ack.hash, packed + 8);
  if (!term_journal::acknowledge(e.wal, ack)) { ++e.bad_acks; return; }
  const auto phase = e.wal.stable.votes.locked.term ? TERM_COMMIT : TERM_PREPARE;
  if (v == 2 && phase == TERM_PREPARE && !e.restored) return; // rebuild the acknowledged state before emitting a share
  if (!send_share(v, phase)) e.error = 13;
}
extern "C" __global__ void tc_term_bridge_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t v = 0; v < PEERS; ++v) {
    const auto& e = endpoints[v]; auto* w = out + 26 * v;
    w[0]=e.error; w[1]=e.seen; w[2]=e.sent; w[3]=e.issued; w[4]=e.verified; w[5]=e.early;
    w[6]=e.released; w[7]=e.bad_acks; w[8]=e.produced; w[9]=e.taken; w[10]=e.wal.stable.votes.prepared.position;
    w[11]=e.wal.stable.votes.locked.position; w[12]=e.restored;
    for (uint32_t i = 0; i < 3; ++i) {
      w[13+i]=e.verified_ns[i]; w[16+i]=e.signed_masks[i]; w[19+i]=e.path_lengths[i];
    }
    for (uint32_t i = 0; i < R; ++i) w[22+i]=e.publish[i];
  }
}

// Reconstruct one validator's safety writer and body store from the bytes
// read back from disk. The live transport and immutable committee stay up.
extern "C" __global__ void tc_term_bridge_restore(const uint8_t* wal, uint32_t wal_n,
                                                   const uint8_t* archive, uint32_t archive_n) {
  constexpr uint32_t v = 2;
  if (!hosted(v)) return;
  auto& e = endpoints[v]; parallel::GridGroup g{nullptr};
  __shared__ uint32_t ok, offset[R], sizes[R];
  if (!g.rank()) {
    ok = !e.restored && !e.sent && e.wal.stable.votes.sequence == 1 && e.seen == 15 &&
         archive_n >= 140 && archive_n <= IO && wal_n && wal_n <= IO;
    if (ok) {
      uint8_t digest[32]; transport::message_id(archive, archive_n - 32, digest);
      const uint8_t domain[32] = "TC/test-term-body-archive/v1";
      ok = equal(digest, archive + archive_n - 32, 32) && equal(digest, e.archive_hash, 32) &&
           equal(archive, domain, 32) && equal(archive + 32, members.genesis, 32) &&
           auth::read32(archive + 64) == MARKET && auth::read32(archive + 68) == v &&
           equal(archive + 72, e.base.id, 32) && auth::read32(archive + 104) == R;
      uint32_t at = 108, limit = archive_n - 32;
      for (uint32_t k = 0; ok && k < R; ++k) {
        if (at > limit || limit - at < 36 || !equal(archive + at, e.ranges[k].orders, 32)) { ok = 0; break; }
        const uint32_t n = auth::read32(archive + at + 32); at += 36;
        if (n > limit - at || n > batch::WIRE_BYTES || n < batch::BODY_HEAD + 16 ||
            auth::read32(archive + at) != batch::BODY_KEPT || auth::read32(archive + at + 4) != 2) { ok = 0; break; }
        offset[k] = at; sizes[k] = n; at += n;
      }
      ok = ok && at == limit;
    }
    if (ok) for (uint32_t k = 0; k < R; ++k) ok &= term_body::release(e.held[k]);
  }
  g.sync(); if (!ok) { if (!g.rank()) e.error = 14; return; }
  // Deliberately clear both old buffers so the recovery must read disk data.
  for (uint32_t i = g.rank(); i < sizeof(e.wal); i += g.size()) reinterpret_cast<uint8_t*>(&e.wal)[i] = 0;
  for (uint32_t k = 0; k < R; ++k) {
    auto& entry = batch::tc_wire[v][k];
    for (uint32_t i = g.rank(); i < sizeof(entry); i += g.size()) reinterpret_cast<uint8_t*>(&entry)[i] = 0;
  }
  g.sync();
  if (!g.rank()) {
    journal::Identity who{}; copy32(who.genesis, members.genesis); who.market = MARKET; who.validator = v;
    term_journal::init(e.wal, who, e.base); uint32_t read = 0;
    ok = term_journal::recover(e.wal, wal, wal_n, members, read, e.crypto) == journal::RECORD && read == wal_n &&
         e.wal.stable.votes.sequence == 1 && term_same_anchor(e.wal.stable.votes.prepared, e.path.anchors[vote_height(v)]) &&
         term_same_anchor(e.wal.stable.votes.locked, e.base);
  }
  g.sync(); if (!ok) { if (!g.rank()) e.error = 15; return; }
  auto& job = batch::tc_batch;
  for (uint32_t k = 0; k < R; ++k) {
    auto& entry = batch::tc_wire[v][k];
    for (uint32_t i = g.rank(); i < sizes[k]; i += g.size()) entry.body[i] = archive[offset[k] + i];
    if (!g.rank()) {
      entry.kind = batch::BODY_KEPT; entry.state = batch::W_JOB; entry.count = 2;
      entry.generation = 100 + k; entry.total = sizes[k]; copy32(entry.id, e.ranges[k].orders);
      job.wire = &entry; job.wire_bad = job.wire_bytes = 0;
    }
    g.sync(); batch::run_verify<int>(g);
    if (!g.rank()) {
      if (job.wire_bad || !equal(job.wire_root, entry.id, 32)) ok = 0;
      else { entry.state = batch::W_HELD; entry.admitted = entry.count; entry.kept_bytes = job.wire_bytes; copy32(entry.root, entry.id); }
    }
    g.sync();
  }
  if (!g.rank()) {
    for (uint32_t k = 0; ok && k < R; ++k) ok = retain(v, k, e.ranges[k]);
    if (!ok) { e.error = 16; return; }
    e.restored = 1;
    if (!send_share(v, TERM_PREPARE)) e.error = 17;
  }
}

#if defined(TC_CB_TERM_STREAM_FIXTURE) && TC_CB_TERM_STREAM_FIXTURE
#include "core_b_term_stream_fixture.cuh"
#endif
