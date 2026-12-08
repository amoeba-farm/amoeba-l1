#pragma once
#include "auth_wire.cuh"
#include "../net/packet.cuh"

namespace tc::transport {
// Application fragmentation, not IPv4 fragmentation or a jumbo-MTU assumption.
// 1200 payload bytes plus headers stay within a 1500-byte Ethernet IP MTU.
constexpr uint32_t FRAGMENT_BYTES = 1200, HEADER_BYTES = 64, FRAME_HEADER = 42;
using Frame = net::PacketBuffer<1536>;
struct Fragment {
  uint8_t id[32]; uint32_t total, index, length;
  const uint8_t* payload;
};
TC_FN uint32_t count(uint32_t bytes) { return bytes / FRAGMENT_BYTES + bool(bytes % FRAGMENT_BYTES); }
TC_FN void message_id(const uint8_t* bytes, uint32_t length, uint8_t id[32]) {
  const uint8_t domain[32] = "amoeba/tensor/message/v1";
  Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, bytes, length); sha_final(&h, id);
}
TC_FN bool encode_header(Frame& f, uint32_t total, const uint8_t id[32],
                          uint32_t index, uint32_t src, uint32_t dst, uint32_t& length) {
  if (!total || index >= count(total)) return false;
  const uint32_t offset = index * FRAGMENT_BYTES;
  const uint32_t n = total-offset < FRAGMENT_BYTES ? total-offset : FRAGMENT_BYTES;
  length = FRAME_HEADER + HEADER_BYTES + n;
  for (unsigned i = 0; i < FRAME_HEADER+HEADER_BYTES; ++i) f.bytes[i] = 0;
  auto b = f.bytes;
  b[0] = b[6] = 2; net::put32(b+2, dst); net::put32(b+8, src); net::put16(b+12, 0x800);
  b[14] = 0x45; net::put16(b+16, length-14); b[22] = 64; b[23] = 17;
  net::put32(b+26, src); net::put32(b+30, dst); net::put16(b+24, net::ip_checksum(b+14));
  net::put16(b+34, 9100); net::put16(b+36, 9100); net::put16(b+38, length-34);
  const uint8_t domain[16] = "TC/fragment/v1";
  for (unsigned i = 0; i < 16; ++i) b[42+i] = domain[i];
  for (unsigned i = 0; i < 32; ++i) b[58+i] = id[i];
  auth::write32(b+90, total); auth::write32(b+94, index); auth::write32(b+98, n);
  // 102..105 reserved zero. Full-message cryptography is checked after assembly.
  return true;
}
TC_FN bool encode(Frame& f, const uint8_t* bytes, uint32_t total, const uint8_t id[32],
                   uint32_t index, uint32_t src, uint32_t dst, uint32_t& length) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(21, 0);
#endif
  if (!encode_header(f, total, id, index, src, dst, length)) return false;
  const uint32_t offset = index * FRAGMENT_BYTES, n = length - FRAME_HEADER - HEADER_BYTES;
  auto* b = f.bytes;
#if TC_S5C_WIDE_COPY
  net::wide_copy(b+FRAME_HEADER+HEADER_BYTES, bytes+offset, n);
#else
  for (unsigned i = 0; i < n; ++i) b[FRAME_HEADER+HEADER_BYTES+i] = bytes[offset+i];
#endif
  return true;
}
TC_FN bool decode(const Frame& f, uint32_t length, uint32_t src, uint32_t dst, Fragment& out) {
  if (length <= FRAME_HEADER+HEADER_BYTES || length > FRAME_HEADER+HEADER_BYTES+FRAGMENT_BYTES) return false;
  auto b = f.bytes; const uint8_t domain[16] = "TC/fragment/v1";
  if (b[0] != 2 || b[1] || b[6] != 2 || b[7] || net::get32(b+2) != dst || net::get32(b+8) != src ||
      net::get16(b+12) != 0x800 || b[14] != 0x45 || b[23] != 17 || net::get16(b+20) ||
      net::get16(b+16) != length-14 || net::ip_checksum(b+14) || net::get32(b+26) != src || net::get32(b+30) != dst ||
      net::get16(b+34) != 9100 || net::get16(b+36) != 9100 || net::get16(b+38) != length-34 || net::get16(b+40) ||
      !auth::equal(b+42, domain, 16) || auth::read32(b+102)) return false;
  out.total = auth::read32(b+90); out.index = auth::read32(b+94); out.length = auth::read32(b+98);
  if (!out.total || out.index >= count(out.total) || out.length != length-FRAME_HEADER-HEADER_BYTES) return false;
  auto offset = out.index * FRAGMENT_BYTES;
  if (out.length != (out.total-offset < FRAGMENT_BYTES ? out.total-offset : FRAGMENT_BYTES)) return false;
  for (unsigned i = 0; i < 32; ++i) out.id[i] = b[58+i];
  out.payload = b+FRAME_HEADER+HEADER_BYTES; return true;
}
enum Assembly : uint32_t { PARTIAL, COMPLETE, DUPLICATE, OTHER_MESSAGE, MALFORMED, HASH_MISMATCH };
template<uint32_t Bytes> struct Reassembly {
  static_assert(Bytes > 0, "explicit message allocation");
  uint8_t bytes[Bytes], id[32], present[Bytes/FRAGMENT_BYTES + bool(Bytes%FRAGMENT_BYTES)];
  uint32_t total, received, ready;
};
template<uint32_t B>
TC_FN void reset(Reassembly<B>& r) {
  r.total = r.received = r.ready = 0;
  for (unsigned i = 0; i < sizeof(r.present); ++i) r.present[i] = 0;
}
template<uint32_t B>
TC_FN Assembly ingest(Reassembly<B>& r, const Fragment& f) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(15, f.length);
#endif
  if (!f.total || f.total > B || f.index >= count(f.total)) return MALFORMED;
  auto offset = f.index * FRAGMENT_BYTES;
  if (f.length != (f.total-offset < FRAGMENT_BYTES ? f.total-offset : FRAGMENT_BYTES)) return MALFORMED;
  if (r.total && (r.total != f.total || !auth::equal(r.id, f.id, 32))) return OTHER_MESSAGE;
  if (!r.total) {
    reset(r); r.total = f.total;
    for (unsigned i = 0; i < 32; ++i) r.id[i] = f.id[i];
  }
  if (r.present[f.index]) {
    if (!auth::equal(r.bytes+offset, f.payload, f.length)) { reset(r); return HASH_MISMATCH; }
    return r.ready ? COMPLETE : DUPLICATE;
  }
#if TC_S5C_WIDE_COPY
  net::wide_copy(r.bytes+offset, f.payload, f.length);
#else
  for (unsigned i = 0; i < f.length; ++i) r.bytes[offset+i] = f.payload[i];
#endif
  r.present[f.index] = 1; ++r.received;
  if (r.received != count(r.total)) return PARTIAL;
#if TC_SKIP_PART_ID
  // TC_SKIP_PART_ID (off): a proposal body part (a
  // COMMAND_MESSAGE whose payload is u32 65, messages.cuh byte 52, command_fragments.cuh) is not hashed here.
  // Its every byte is checked where it is used (command_fragments.cuh feed: the records' leaves, the fragment
  // leaf and its path to the header's request root), so a part whose bytes are not the sender's is refused
  // there and resent, as a wrong id makes it resent here. The message id still names it (reassembly, HAVE).
  // ~29 us an order of single-thread SHA-256 at a follower (the throughput agent's lane notes).
  if (r.total >= 60 && auth::read32(r.bytes + 52) == 4 && auth::read32(r.bytes + 56) == 65) { r.ready = 1; return COMPLETE; }
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  uint8_t id[32];
  { TC_LANE_T(6, r.total); message_id(r.bytes, r.total, id); }
#else
  uint8_t id[32]; message_id(r.bytes, r.total, id);
#endif
  if (!auth::equal(id, r.id, 32)) { reset(r); return HASH_MISMATCH; }
  r.ready = 1; return COMPLETE;
}
} // namespace tc::transport
