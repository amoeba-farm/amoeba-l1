#pragma once
#include "history_job.cuh"
#include "../protocol/actor.cuh"

namespace tc::parallel {
// Signature checks on the grid's lanes, ahead of the authority's own checks.
//
//
// Before a validator's turn takes in a message, its authority lists the
// signatures the message carries that it has not checked yet: a vote's or a
// proposal's or a new-view report's signature, and every signature of each
// certificate (a proposal's justification, a report's high certificate, a
// prepare, pre-commit, timeout or commit certificate). If there are any, the
// turn waits while the grid checks them, one lane each, with the same
// check_vote the authority would call. The authority then
//   - puts each single signature that checked into its cache of single
//     signatures (CryptoScratch::votes), and
//   - decides each certificate by certificate_verdict, the rule
//     check_certificate applies, over the lanes' answers; one that passes goes
//     into its certificate cache. The verdict names the same rejected
//     signature as the serial check would.
// Then the message is taken in exactly as before (accept_message), whose
// checks now find these answers in the caches. Nothing is accepted on the
// lanes' say alone: a key enters a cache only for a check that passed, keys
// bind every byte the check reads, and a certificate the lanes found wanting
// is simply checked again, serially, and refused there. So what is accepted,
// and when, is what the serial path decides; only its time changes.
//
// Ownership: the authority (rank 0, the turn's owner) writes the job while it
// is EMPTY, and reads `ok` once it is READY; lane r writes ok[r] and
// scratch[r] only, in QUEUED, between two grid barriers. The committee and
// the items are read-only while QUEUED.
template<uint32_t N, uint32_t H> struct CheckJob {
  static constexpr uint32_t ITEMS = 2 * N + 2;
  const consensus::Committee<N>* committee;
  const void* owner;
  uint32_t phase, error, count, certificates, singles, pad[3];
  // The committee's configuration digest when the job was made: the answers
  // are bound to it, and dropped if it changed before they are used.
  uint8_t configuration[32];
  consensus::Statement statements[ITEMS];
  consensus::Signature signatures[ITEMS];
  uint32_t ok[ITEMS], single[ITEMS];
  consensus::Certificate<N> certificate[2];
  uint32_t first[2], rejected[2];
  // What the message decodes to (the authority's scratch for listing).
  consensus::Vote vote;
  consensus::NewView<N> report;
  consensus::Command<N,H> command;
  consensus::CryptoScratch scratch[ITEMS];
  uint64_t jobs, items, singles_cached, certificates_cached, certificates_refused;
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  uint32_t win, win_pad[3];  // a window piece's leaves queued (consensus::tc_window_pre)
  consensus::TentativeReceipt win_head; consensus::Certificate<N> win_proof; consensus::WindowPiece win_piece;  // precheck_queue's parse of it
#endif
#if TC_FRAG_GRID
  uint32_t frag, frag_pad[3];  // a received fragment's leaves and subroot queued (consensus::tc_frag_pre), record section 31
#endif
  TC_FN void reset() {
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
    win = 0;
#endif
#if TC_FRAG_GRID
    frag = 0;
#endif
    committee = nullptr; owner = nullptr; phase = JOB_EMPTY; error = count = certificates = singles = 0;
    jobs = items = singles_cached = certificates_cached = certificates_refused = 0;
  }
  // The lanes: item r on task rank r, then every block meets.
  template<typename Group=BlockGroup>
  __device__ __noinline__ void run(Group group={}) {
    if (phase != JOB_QUEUED) return;
    auto r = group.task_rank();
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
    if (win) {
      auto& w = consensus::tc_window_pre;
      for (uint32_t i = r; i < w.count; i += group.size()) if (!consensus::window_leaf_pre(w, i, w.leaves[i])) atomicOr(&w.failed, 1u);
      group.sync();
      for (uint32_t j = 1; (w.count >> j) != 0; ++j) { consensus::window_level(w.leaves, w.nodes, w.count, j, r, group.size()); group.sync(); }
      if (!group.rank()) consensus::window_range(w.leaves, w.nodes, w.count, 0, w.count, w.root);
    }
#endif
#if TC_FRAG_GRID
    if (frag) {
      // The fragment's record leaves, a lane each, then the subroot level by level (the window-tree builder).
      auto& w = consensus::tc_frag_pre;
      for (uint32_t i = r; i < w.count; i += group.size()) proposal::body_leaf(w.payload + 4 + w.offsets[i], w.leaves[i]);
      group.sync();
      for (uint32_t j = 1; (w.count >> j) != 0; ++j) { consensus::window_level(w.leaves, w.nodes, w.count, j, r, group.size()); group.sync(); }
      if (!group.rank()) consensus::window_range(w.leaves, w.nodes, w.count, 0, w.count, w.subroot);
    }
#endif
#if TC_CHECK_WARP
    // A warp an item (consensus::check_vote_warp): about a third of one lane's time on a fast-key vote.
    // No early return: whatever else the job holds runs before or after this, on the same path
    // (the lane agent's window leaves, TC_LANE_WINDOW_LEAVES, compose with it when merged).
    if (group.size() % 32 == 0) {
      for (unsigned w = group.rank() / 32; w < count; w += group.size() / 32) {
        const bool v = consensus::check_vote_warp(*committee, statements[w], signatures[w], scratch[w]);
        if (!(threadIdx.x & 31)) { ok[w] = v; group.worked(); }
      }
    } else if (r < count) { ok[r] = consensus::check_vote(*committee, statements[r], signatures[r], scratch[r]); group.worked(); }
#else
    if (r < count) { ok[r] = consensus::check_vote(*committee, statements[r], signatures[r], scratch[r]); group.worked(); }
#endif
    group.sync();
    if (!group.rank()) phase = JOB_READY;
    group.sync();
  }
};
// A certificate's verdict from the lanes' answers: items first..first+count-1
// are its signatures, in its order. The rule is check_certificate's.
template<uint32_t N, uint32_t H>
TC_FN bool job_verdict(const CheckJob<N,H>& j, const consensus::Committee<N>& c, const consensus::Certificate<N>& q,
                       uint32_t first, uint32_t& rejected) {
  return consensus::certificate_verdict(c, q, [&](unsigned i) { return j.ok[first + i] != 0; }, rejected);
}
template<uint32_t N>
TC_FN void configuration_digest(const consensus::Committee<N>& c, uint8_t out[32]) {
  Sha256 h; sha_init(&h); consensus::configuration_hash(h, c); sha_final(&h, out);
}
// The authority, before taking in `bytes`: list what is unchecked and queue
// the job. False when there is nothing to check (or the message does not
// parse: accept_message refuses it as before).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool precheck_queue(CheckJob<N,H>& j, consensus::Actor<R,S,H,B,N,Bytes>& a,
                                                  const uint8_t* bytes, uint32_t size) {
  using namespace consensus;
  if (j.phase != JOB_EMPTY || j.error) return false;
  auto& r = a.replica; auto& safety = r.stable.safety; auto& crypto = a.scratch.crypto;
  if (r.stable.halted || r.stable.stopped) return false;
  wire::Reader reader{bytes, size, 0, true}; uint32_t kind = 0;
  if (!read_header(reader, a.genesis.id, safety.market, kind)) return false;
  j.count = j.certificates = j.singles = 0;
  const auto& c = a.committee;
  auto single = [&](const Statement& s, const Signature& sig) {
    if (j.count >= j.ITEMS || sig.signer >= N || sig.length > sizeof(sig.bytes)) return;
    uint8_t key[32]; vote_key(c, s, sig, key);
    if (cache_has(crypto.votes, key)) return;
    j.single[j.singles++] = j.count; j.statements[j.count] = s; j.signatures[j.count] = sig; ++j.count;
  };
  auto certificate = [&](const Certificate<N>& q) {
    if (!q.count || q.count > N || !q.statement.view || j.certificates == 2 || j.count + q.count > j.ITEMS) return;
    uint8_t key[32]; certificate_key(c, q, key);
    if (cache_has(crypto.cache, key)) return;
    j.certificate[j.certificates] = q; j.first[j.certificates++] = j.count;
    for (unsigned i = 0; i < q.count; ++i) { j.statements[j.count] = q.statement; j.signatures[j.count] = q.signatures[i]; ++j.count; }
  };
  if (kind == VOTE_MESSAGE) {
    wire::decode(reader, j.vote);
    if (!reader.end() || j.vote.statement.view != safety.view) return false;
    single(j.vote.statement, j.vote.signature);
  } else if (kind == NEW_VIEW_MESSAGE) {
    wire::decode(reader, j.report);
    if (!reader.end() || j.report.report.statement.view != safety.view) return false;
    single(j.report.report.statement, j.report.report.signature); certificate(j.report.high);
  } else if (kind == COMMAND_MESSAGE) {
    auto& command = j.command;
#if TC_PROPOSAL_FRAGMENTS
    // S5b B: a node's header form is checked as its command (the proposal's
    // signature and justify); a fragment carries no signature (none here).
    const uint32_t left = reader.size - reader.used;
#if TC_FRAG_GRID
    // A body fragment: its leaves and subroot on the lanes (feed takes them, command_fragments.cuh FragPre).
    if (left >= 4 && auth::read32(reader.data + reader.used) == FRAG_PART_KIND) {
      if (!frag_pre_parse(tc_frag_pre, reader.data + reader.used, left)) return false;
      j.count = j.certificates = j.singles = 0; j.frag = 1; j.owner = &a; ++j.jobs; j.phase = JOB_QUEUED;
      atomicAdd(&tc_frag_pre_counts[0], 1ull);
      return true;
    }
#endif
    if (left >= 8 + proposal::HEADER_BYTES && auth::read32(reader.data + reader.used) == FRAG_HEAD_KIND) {
      wire::Reader inner{reader.data + reader.used + 4, left - 4 - proposal::HEADER_BYTES, 0, true};
      decode_command(inner, command, false);
      if (!inner.end()) return false;
    } else {
      decode_command(reader, command);
      if (!reader.end()) return false;
    }
#else
    decode_command(reader, command);
    if (!reader.end()) return false;
#endif
    if (command.kind == STORE_PREFIX) { single(command.proposal.statement, command.proposal.signature); certificate(command.proof); }
    else if (command.kind == DECISION) { certificate(command.proof); certificate(command.decision); }
    else if (command.kind == PREPARE_CERTIFICATE || command.kind == PRECOMMIT_CERTIFICATE || command.kind == TIMEOUT_CERTIFICATE)
      certificate(command.proof);
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  } else if (kind == TENTATIVE_WINDOW_MESSAGE) {
    // A window piece: parsed as accept_window parses it; its leaves on the lanes (receipts.cuh WindowPre).
    auto& w = tc_window_pre; TentativeReceipt& head = j.win_head;
    decode_window_head(reader, head); wire::decode(reader, j.win_proof);
    const uint32_t count = reader.u32(), requests = reader.u32();
    WindowPiece& piece = j.win_piece; decode_window_piece(reader, piece);
    if (!reader.ok || !count || count > H || count > RECEIPT_PIECE || !piece_shape(head.leaves, piece.first, count) || requests ||
        uint64_t(count) * WINDOW_LEAF_BYTES != uint64_t(reader.size - reader.used)) return false;
    w.owner = &a; w.bytes = bytes; w.size = size; w.base = reader.used; w.count = count; w.at = piece.first;
    w.first = head.first; w.arrival_size = head.arrival.size; w.failed = 0; w.ready = 0;
    j.count = j.certificates = j.singles = 0; j.win = 1; j.owner = &a; ++j.jobs; j.phase = JOB_QUEUED;
    atomicAdd(&tc_window_pre_counts[0], 1ull);
    return true;
#endif
  } else return false;
  if (!j.count) return false;
  j.committee = &a.committee; j.owner = &a; configuration_digest(c, j.configuration);
  ++j.jobs; j.items += j.count; j.phase = JOB_QUEUED;
  return true;
}
// The authority, once the lanes are done: the answers into its caches.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void precheck_finish(CheckJob<N,H>& j, consensus::Actor<R,S,H,B,N,Bytes>& a) {
  using namespace consensus;
  if (j.phase != JOB_READY) { j.error = 1; return; }
  j.phase = JOB_EMPTY;
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  if (j.win) { j.win = 0; if (tc_window_pre.owner == &a) tc_window_pre.ready = 1; return; }
#endif
#if TC_FRAG_GRID
  if (j.frag) { j.frag = 0; if (j.owner == &a) tc_frag_pre.ready = 1; return; }
#endif
  uint8_t now[32]; configuration_digest(a.committee, now);
  if (j.owner != &a || j.committee != &a.committee || !equal(now, j.configuration, 32)) return; // checked under another committee
  auto& crypto = a.scratch.crypto; uint8_t key[32];
  for (unsigned i = 0; i < j.singles; ++i) {
    auto at = j.single[i];
    if (!j.ok[at]) continue;
    vote_key(a.committee, j.statements[at], j.signatures[at], key); cache_put(crypto.votes, key); ++j.singles_cached;
  }
  for (unsigned k = 0; k < j.certificates; ++k) {
    const auto& q = j.certificate[k]; const auto first = j.first[k];
    if (job_verdict(j, a.committee, q, first, j.rejected[k])) {
      certificate_key(a.committee, q, key); cache_put(crypto.cache, key); ++j.certificates_cached;
    } else ++j.certificates_refused;
  }
}
#if TC_CLIENT_PRECHECK
// The client's verifications on the lanes: before the client takes in
// a decision (FINAL_ACK: its prepare and commit certificates) or the header of the node it fetched
// (the proposal's signature and its justify), the signatures it has not checked go on the grid as
// for a validator (precheck_queue), and the answers into the client's own caches; client_receive
// then finds them there. Only what client_receive would verify is listed (the same early-outs), a
// key enters a cache only for a check that passed, and anything else is checked serially as
// before: what the client accepts, and when, is unchanged; only its time.
template<uint32_t N, uint32_t H, typename Client>
static __device__ __noinline__ bool client_precheck_queue(CheckJob<N,H>& j, Client& c, const consensus::Committee<N>& given,
                                                         const uint8_t genesis_id[32], const uint8_t* bytes, uint32_t size) {
  using namespace consensus;
  if (j.phase != JOB_EMPTY || j.error || c.error) return false;
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  j.win = 0;  // merge of the lane and latency work: a client job never runs a stale window block
#endif
#if TC_FRAG_GRID
  j.frag = 0;  // a client job never runs a stale fragment block
#endif
  const auto& cm = client_committee(c, given); auto& crypto = c.crypto;
  wire::Reader reader{bytes, size, 0, true}; uint32_t kind = 0;
  if (!read_header(reader, genesis_id, c.safety.market, kind) || kind != COMMAND_MESSAGE) return false;
  j.count = j.certificates = j.singles = 0;
  auto single = [&](const Statement& s, const Signature& sig) {
    if (j.count >= j.ITEMS || sig.signer >= N || sig.length > sizeof(sig.bytes)) return;
    uint8_t key[32]; vote_key(cm, s, sig, key);
    if (cache_has(crypto.votes, key)) return;
    j.single[j.singles++] = j.count; j.statements[j.count] = s; j.signatures[j.count] = sig; ++j.count;
  };
  auto certificate = [&](const Certificate<N>& q) {
    if (!q.count || q.count > N || !q.statement.view || j.certificates == 2 || j.count + q.count > j.ITEMS) return;
    uint8_t key[32]; certificate_key(cm, q, key);
    if (cache_has(crypto.cache, key)) return;
    j.certificate[j.certificates] = q; j.first[j.certificates++] = j.count;
    for (unsigned i = 0; i < q.count; ++i) { j.statements[j.count] = q.statement; j.signatures[j.count] = q.signatures[i]; ++j.count; }
  };
  auto& command = j.command;
#if TC_PROPOSAL_FRAGMENTS
  const uint32_t left = reader.size - reader.used;
  if (left >= 8 + proposal::HEADER_BYTES && auth::read32(reader.data + reader.used) == FRAG_HEAD_KIND) {
    wire::Reader inner{reader.data + reader.used + 4, left - 4 - proposal::HEADER_BYTES, 0, true};
    decode_command(inner, command, false);
    if (!inner.end()) return false;
  } else {
    decode_command(reader, command);
    if (!reader.end()) return false;
  }
#else
  decode_command(reader, command);
  if (!reader.end()) return false;
#endif
  if (command.kind == DECISION) {
    const auto& q = command.decision.statement;
    const auto at = find(c.history, c.safety.committed);
    if (at < c.history.count && q.view <= c.history.entries[at].node.view) return false;  // already final: not verified
#if TC_CLIENT_DECISION_HELD
    if (c.pending_decision.decision.count && q.view == c.pending_decision.decision.statement.view) return false;
#endif
    certificate(command.proof); certificate(command.decision);
  } else if (command.kind == STORE_PREFIX) {
    if (!c.fetch_pending || !equal(c.wanted, command.node.id, 32)) return false;  // taken only as its fetch's answer
    single(command.proposal.statement, command.proposal.signature); certificate(command.proof);
  } else return false;
  if (!j.count) return false;
  j.committee = &cm; j.owner = &c; configuration_digest(cm, j.configuration);
  ++j.jobs; j.items += j.count; j.phase = JOB_QUEUED;
  return true;
}
template<uint32_t N, uint32_t H, typename Client>
static __device__ __noinline__ void client_precheck_finish(CheckJob<N,H>& j, Client& c, const consensus::Committee<N>& given) {
  using namespace consensus;
  if (j.phase != JOB_READY) { j.error = 1; return; }
  j.phase = JOB_EMPTY;
  const auto& cm = client_committee(c, given);
  uint8_t now[32]; configuration_digest(cm, now);
  if (j.owner != &c || j.committee != &cm || !equal(now, j.configuration, 32)) return; // checked under another committee
  auto& crypto = c.crypto; uint8_t key[32];
  for (unsigned i = 0; i < j.singles; ++i) {
    auto at = j.single[i];
    if (!j.ok[at]) continue;
    vote_key(cm, j.statements[at], j.signatures[at], key); cache_put(crypto.votes, key); ++j.singles_cached;
  }
  for (unsigned k = 0; k < j.certificates; ++k) {
    const auto& q = j.certificate[k]; const auto first = j.first[k];
    if (job_verdict(j, cm, q, first, j.rejected[k])) {
      certificate_key(cm, q, key); cache_put(crypto.cache, key); ++j.certificates_cached;
    } else ++j.certificates_refused;
  }
}
#endif
} // namespace tc::parallel
