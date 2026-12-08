#pragma once
#include "auth_wire.cuh"

namespace tc::journal {
// GPU-created, hash-chained, opaque records. The storage helper is trusted for
// write+fsync ordering, not for protocol decisions. Hashes detect corruption;
// they do not prove a disk flushed or prevent malicious storage rollback.
constexpr uint32_t HEADER_BODY_BYTES = 120, HEADER_BYTES = 152, FOOTER_BYTES = 32;
struct Cursor { uint64_t sequence; uint8_t hash[32]; };
struct Identity { uint8_t genesis[32]; uint32_t validator, market; };
struct Ack { uint64_t sequence; uint8_t hash[32]; };
template<uint32_t PayloadBytes> struct Fence {
  static_assert(PayloadBytes <= UINT32_MAX-HEADER_BYTES-FOOTER_BYTES, "record allocation must fit its canonical length");
  Cursor stable;
  Identity identity;
  uint32_t pending, length;
  Ack expected;
  uint8_t bytes[HEADER_BYTES + PayloadBytes + FOOTER_BYTES];
};
TC_FN void digest(const uint8_t* bytes, uint32_t length, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/journal-hash/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, bytes, length); sha_final(&h, out);
}
TC_FN void header_digest(const uint8_t* bytes, uint8_t out[32]) {
  const uint8_t domain[32] = "amoeba/tensor/journal-head/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32);
  sha_update(&h, bytes, HEADER_BODY_BYTES); sha_final(&h, out);
}
template<uint32_t P>
TC_FN void init(Fence<P>& f, const Identity& identity) {
  f.stable = {}; f.identity = identity; f.pending = f.length = 0; f.expected = {};
}
template<uint32_t P>
TC_FN bool stage(Fence<P>& f, uint32_t kind, const uint8_t* payload, uint32_t length) {
  if (f.pending || !kind || length > P || f.stable.sequence == UINT64_MAX) return false;
  const uint8_t domain[32] = "amoeba/tensor/journal/v1";
  auto b = f.bytes;
  for (unsigned i = 0; i < 32; ++i) { b[i] = domain[i]; b[32+i] = f.identity.genesis[i]; b[88+i] = f.stable.hash[i]; }
  auth::write32(b+64, f.identity.validator); auth::write32(b+68, f.identity.market);
  auth::write64(b+72, f.stable.sequence+1); auth::write32(b+80, kind); auth::write32(b+84, length);
  header_digest(b, b+HEADER_BODY_BYTES);
  for (unsigned i = 0; i < length; ++i) b[HEADER_BYTES+i] = payload[i];
  f.length = HEADER_BYTES + length + FOOTER_BYTES;
  f.expected.sequence = f.stable.sequence+1;
  digest(b, HEADER_BYTES+length, f.expected.hash);
  for (unsigned i = 0; i < 32; ++i) b[HEADER_BYTES+length+i] = f.expected.hash[i];
  f.pending = 1; return true;
}
#if TC_PROPOSAL_FRAGMENTS
// S5b B: one more record behind the staged one(s), chained from the last
// (a node's header and fragment records, flushed as one; `expected` is the
// last record's cursor, what the storage helper acknowledges). The fence's
// buffer must hold them all (replica.cuh sizes it for a node's records).
template<uint32_t P>
TC_FN bool stage_more(Fence<P>& f, uint32_t kind, const uint8_t* payload, uint32_t length) {
  if (!f.pending || !kind || f.expected.sequence == UINT64_MAX ||
      uint64_t(f.length) + HEADER_BYTES + length + FOOTER_BYTES > sizeof(f.bytes)) return false;
  const uint8_t domain[32] = "amoeba/tensor/journal/v1";
  auto b = f.bytes + f.length;
  for (unsigned i = 0; i < 32; ++i) { b[i] = domain[i]; b[32+i] = f.identity.genesis[i]; b[88+i] = f.expected.hash[i]; }
  auth::write32(b+64, f.identity.validator); auth::write32(b+68, f.identity.market);
  auth::write64(b+72, f.expected.sequence+1); auth::write32(b+80, kind); auth::write32(b+84, length);
  header_digest(b, b+HEADER_BODY_BYTES);
  for (unsigned i = 0; i < length; ++i) b[HEADER_BYTES+i] = payload[i];
  f.length += HEADER_BYTES + length + FOOTER_BYTES;
  f.expected.sequence = f.expected.sequence+1;
  digest(b, HEADER_BYTES+length, f.expected.hash);
  for (unsigned i = 0; i < 32; ++i) b[HEADER_BYTES+length+i] = f.expected.hash[i];
  return true;
}
#endif
template<uint32_t P>
TC_FN bool acknowledge(Fence<P>& f, const Ack& ack) {
  if (!f.pending || ack.sequence != f.expected.sequence || !auth::equal(ack.hash, f.expected.hash, 32)) return false;
  f.stable.sequence = ack.sequence;
  for (unsigned i = 0; i < 32; ++i) f.stable.hash[i] = ack.hash[i];
  f.pending = 0; return true;
}
enum ReadResult : uint32_t { RECORD, END, TORN_TAIL, CORRUPT, ALLOCATION_UNAVAILABLE, GPU_PENDING };
struct RecordView { uint32_t kind, length, record_bytes; const uint8_t* payload; Cursor next; };
// Called only over an actual EOF-bounded journal read. Does not mutate the
// recovery cursor: GPU semantic replay must also pass before accepting next.
TC_FN ReadResult read(const uint8_t* bytes, uint64_t available, uint32_t payload_capacity,
                       const Identity& identity, const Cursor& prior, RecordView& result) {
  result = {};
  if (!available) return END;
  if (available < HEADER_BYTES) return TORN_TAIL;
  // Check framing integrity before trusting its claimed payload length. Otherwise
  // a length-bit corruption could look like an incomplete tail and discard an
  // acknowledged vote. The footer alone cannot distinguish those cases.
  uint8_t head[32]; header_digest(bytes, head);
  if (!auth::equal(head, bytes+HEADER_BODY_BYTES, 32)) return CORRUPT;
  const uint8_t domain[32] = "amoeba/tensor/journal/v1";
  if (!auth::equal(bytes, domain, 32) || !auth::equal(bytes+32, identity.genesis, 32) ||
      auth::read32(bytes+64) != identity.validator || auth::read32(bytes+68) != identity.market ||
      prior.sequence == UINT64_MAX || auth::read64(bytes+72) != prior.sequence+1 ||
      !auth::equal(bytes+88, prior.hash, 32) || !auth::read32(bytes+80)) return CORRUPT;
  auto length = auth::read32(bytes+84);
  if (length > payload_capacity || length > UINT32_MAX-HEADER_BYTES-FOOTER_BYTES) return ALLOCATION_UNAVAILABLE;
  auto full = HEADER_BYTES + length + FOOTER_BYTES;
  if (available < full) return TORN_TAIL;
  uint8_t id[32]; digest(bytes, HEADER_BYTES+length, id);
  if (!auth::equal(id, bytes+HEADER_BYTES+length, 32)) return CORRUPT;
  result.kind = auth::read32(bytes+80); result.length = length;
  result.payload = bytes+HEADER_BYTES; result.record_bytes = full;
  result.next.sequence = prior.sequence+1;
  for (unsigned i = 0; i < 32; ++i) result.next.hash[i] = id[i];
  return RECORD;
}
} // namespace tc::journal
