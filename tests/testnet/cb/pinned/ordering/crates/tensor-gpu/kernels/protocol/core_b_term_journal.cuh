#pragma once
#if defined(TC_CB_TERM_SHADOW_WIRE) && TC_CB_TERM_SHADOW_WIRE
#include "core_b_term_wire.cuh"
#include "journal.cuh"

namespace tc::consensus::coreb::term_journal {

constexpr uint32_t FIXED_BYTES = 260;
constexpr uint32_t RECORD_KIND = 0x5445524d;

template<uint32_t N> constexpr uint32_t max_snapshot_bytes =
    FIXED_BYTES + term_wire::HEADER_BYTES + 12 + N * term_wire::SUPPORT_BYTES + TERM_PROOF_RANGES * term_wire::RANGE_BYTES;

template<uint32_t N> struct Snapshot {
  TermVoteState votes;
  TermPrefixCertificate<N> lock_prepare;
};

TC_FN void put_anchor(wire::Writer& out, const TermAnchor& anchor) {
  out.u64(anchor.term); out.u64(anchor.position); out.bytes(anchor.id, 32);
}

TC_FN void get_anchor(wire::Reader& in, TermAnchor& anchor) {
  anchor.term = in.u64(); anchor.position = in.u64(); in.bytes(anchor.id, 32);
}

TC_FN bool valid_state(const TermVoteState& s, const TermAnchor& base, uint64_t minimum_sequence) {
  if (base.term || base.position == UINT64_MAX || zero32(base.id) ||
      !s.sequence || s.sequence < minimum_sequence || !s.installed || s.installed > s.promised || s.promised == UINT64_MAX ||
      s.prepared.term > s.installed || s.locked.term > s.installed || zero32(s.prepared.id) || zero32(s.locked.id) ||
      s.prepared.position == UINT64_MAX || s.locked.position == UINT64_MAX) return false;
  if (s.prepared.term ? s.prepared.position <= base.position : !term_same_anchor(s.prepared, base)) return false;
  if (s.locked.term ? s.locked.position <= base.position : !term_same_anchor(s.locked, base)) return false;
  if (s.locked.term == s.installed &&
      (s.locked.position > s.prepared.position ||
       (s.locked.position == s.prepared.position && !term_same_anchor(s.locked, s.prepared)))) return false;
  return true;
}

TC_FN void checksum(const uint8_t* bytes, uint32_t length, uint8_t digest[32]) {
  Sha256 h;
  sha_init(&h); sha_update(&h, bytes, length); sha_final(&h, digest);
}

// A committed lock's PREPARE proof travels with each snapshot so recovery
// can report that lock even if its original inbound vote slots were released.
template<uint32_t N>
TC_FN bool put(wire::Writer& out, const uint8_t genesis[32], uint32_t market, uint32_t identity,
               const TermAnchor& base, const Snapshot<N>& snapshot) {
  const auto& s = snapshot.votes;
  const auto& proof = snapshot.lock_prepare;
  if (identity >= N || !valid_state(s, base, 1)) return false;
  const uint32_t proof_size = s.locked.term ? term_wire::proof_bytes<N>(proof.votes.signers, proof.count) : 0;
  if ((s.locked.term && !proof_size) || (!s.locked.term && (proof.votes.signers || proof.count)) ||
      !out.ok || out.used > out.capacity || FIXED_BYTES + proof_size > out.capacity - out.used) return false;

  const uint32_t start = out.used;
  if (proof_size) {
    wire::Writer nested{out.data + start + FIXED_BYTES - 32, proof_size, 0, true};
    if (!term_wire::put_proof(nested, genesis, market, term_wire::Header{TERM_PREPARE, s.locked}, proof)) return false;
  }
  const uint8_t domain[16] = "TC/term-jrn/v1";
  out.bytes(domain, 16); out.bytes(genesis, 32); out.u32(market); out.u32(identity);
  put_anchor(out, base);
  out.u64(s.sequence); out.u64(s.installed); out.u64(s.promised);
  put_anchor(out, s.prepared); put_anchor(out, s.locked);
  out.u32(proof_size);
  out.used += proof_size;
  uint8_t digest[32];
  checksum(out.data + start, out.used - start, digest);
  out.bytes(digest, 32);
  return out.ok;
}

// The caller restores the checked bodies or the exact certified state before
// using the decoded session to sign. The journal itself holds no live spans.
template<uint32_t N>
TC_FN bool take(const uint8_t* bytes, uint32_t length, const Committee<N>& committee, uint32_t market,
                uint32_t identity, const TermAnchor& base, uint64_t minimum_sequence, Snapshot<N>& snapshot,
                CryptoScratch& scratch) {
  if (length < FIXED_BYTES || length > max_snapshot_bytes<N> || identity >= N || !committee.weights[identity] ||
      !term_fixed_authority(committee)) return false;
  uint8_t digest[32];
  checksum(bytes, length - 32, digest);
  if (!equal(digest, bytes + length - 32, 32)) return false;

  wire::Reader in{bytes, length - 32, 0, true};
  const uint8_t domain[16] = "TC/term-jrn/v1";
  uint8_t tag[16], chain[32];
  in.bytes(tag, 16); in.bytes(chain, 32);
  const uint32_t m = in.u32(), author = in.u32();
  TermAnchor anchor;
  get_anchor(in, anchor);
  if (!in.ok || !equal(tag, domain, 16) || !equal(chain, committee.genesis, 32) || m != market || author != identity ||
      !term_same_anchor(anchor, base)) return false;

  auto& s = snapshot.votes;
  s.sequence = in.u64(); s.installed = in.u64(); s.promised = in.u64();
  get_anchor(in, s.prepared); get_anchor(in, s.locked);
  const uint32_t proof_size = in.u32();
  if (!in.ok || proof_size != length - FIXED_BYTES || !valid_state(s, base, minimum_sequence)) return false;
  auto& proof = snapshot.lock_prepare;
  if (!s.locked.term) {
    proof.votes.signers = 0;
    proof.count = 0;
    return !proof_size && in.end();
  }
  term_wire::Header head;
  return term_wire::read_proof(bytes + in.used, proof_size, committee.genesis, market, head, proof) &&
         head.phase == TERM_PREPARE && term_same_anchor(head.target, s.locked) &&
         term_verify_prefix(committee, market, TERM_PREPARE, s.locked, proof, scratch);
}

// A dedicated hash-chained journal uses the existing exact cursor fence.
// A storage adapter may return its acknowledgement only after durable append.
// Preparing a record leaves the vote state and its lock proof untouched.
template<uint32_t N> struct Writer {
  journal::Fence<max_snapshot_bytes<N>> log;
  TermAnchor base;
  Snapshot<N> stable, pending;
  uint8_t payload[max_snapshot_bytes<N>];
};

template<uint32_t N>
TC_FN void init(Writer<N>& out, const journal::Identity& identity, const TermAnchor& verified_base) {
  journal::init(out.log, identity);
  out.base = verified_base;
  out.stable.votes = {1, 1, 0, verified_base, verified_base};
  out.stable.lock_prepare.votes.signers = 0;
  out.stable.lock_prepare.count = 0;
}

template<uint32_t N>
TC_FN bool stage(Writer<N>& out) {
  const auto& id = out.log.identity;
  wire::Writer encoded{out.payload, sizeof(out.payload), 0, true};
  return out.log.stable.sequence != UINT64_MAX && out.pending.votes.sequence == out.log.stable.sequence + 1 &&
         put(encoded, id.genesis, id.market, id.validator, out.base, out.pending) &&
         journal::stage(out.log, RECORD_KIND, encoded.data, encoded.used);
}

template<uint32_t N>
TC_FN bool prepare(Writer<N>& out, const TermPrepareIntent& intent) {
  if (out.log.pending) return false;
  out.pending = out.stable;
  return term_prepare_ack(out.pending.votes, intent) && stage(out);
}

template<uint32_t N>
TC_FN bool commit(Writer<N>& out, const TermCommitIntent<N>& intent) {
  if (out.log.pending) return false;
  out.pending = out.stable;
  if (!term_commit_ack(out.pending.votes, intent)) return false;
  out.pending.lock_prepare = intent.prepare;
  return stage(out);
}

template<uint32_t N>
TC_FN bool promise(Writer<N>& out, const TermPromiseIntent& intent) {
  if (out.log.pending) return false;
  out.pending = out.stable;
  return term_promise_ack(out.pending.votes, intent) && stage(out);
}

template<uint32_t N>
TC_FN bool install(Writer<N>& out, const TermInstallIntent& intent, const TermAnchor& recovered_base) {
  if (out.log.pending) return false;
  out.pending = out.stable;
  return term_install_ack(out.pending.votes, intent, recovered_base) && stage(out);
}

template<uint32_t N>
TC_FN bool acknowledge(Writer<N>& out, const journal::Ack& ack) {
  if (!journal::acknowledge(out.log, ack)) return false;
  out.stable = out.pending;
  return true;
}

// The recovery owner holds back vote and report emission until it can
// materialize the restored prepared path and lock, or their certified state.
// A caller that supplies a frontier has checked the exact bodies on this
// prepared path through that position. Retry a blocked record at the same cursor.
template<uint32_t N>
TC_FN journal::ReadResult recover(Writer<N>& out, const uint8_t* bytes, uint64_t length,
                                  const Committee<N>& committee, uint32_t& consumed, CryptoScratch& scratch,
                                  uint64_t restored_prepared_position = UINT64_MAX) {
  consumed = 0;
  if (out.log.pending) return journal::GPU_PENDING;
  journal::RecordView record;
  const auto& id = out.log.identity;
  const auto status = journal::read(bytes, length, max_snapshot_bytes<N>, id, out.log.stable, record);
  if (status != journal::RECORD) return status;
  if (record.kind != RECORD_KIND ||
      !take(record.payload, record.length, committee, id.market, id.validator, out.base, record.next.sequence,
            out.pending, scratch) || out.pending.votes.sequence != record.next.sequence) return journal::CORRUPT;
  if (out.pending.votes.prepared.position > restored_prepared_position) return journal::GPU_PENDING;
  out.log.stable = record.next;
  out.stable = out.pending;
  consumed = record.record_bytes;
  return journal::RECORD;
}

}  // namespace tc::consensus::coreb::term_journal
#endif
