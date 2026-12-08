#pragma once
#include "../tc.cuh"

namespace tc::net {
#if TC_S5C_WIDE_COPY
// S5c (item 3, tx/rx): a byte copy by 4-byte words (TC_S5C_WIDE_COPY). The
// destination is aligned first; a source at another alignment is read as
// aligned words and shifted into place (__funnelshift_r): an aligned word read
// holds at least one byte of the source, never past its 4-byte granule. Off: the
// byte loop as before. Same bytes in every case.
TC_FN void wide_copy(uint8_t* d, const uint8_t* s, uint32_t n) {
  while (n && (reinterpret_cast<uintptr_t>(d) & 3)) { *d++ = *s++; --n; }
  const uint32_t words = n / 4, sh = uint32_t(reinterpret_cast<uintptr_t>(s) & 3);
  auto* dw = reinterpret_cast<uint32_t*>(d);
  if (!sh) {
    const auto* sw = reinterpret_cast<const uint32_t*>(s);
#if defined(TC_LANE_COPY_ILP) && TC_LANE_COPY_ILP
    // Eight loads in flight before their stores (the callers' buffers never
    // overlap), where the word loop waited a memory latency a word (the compiler cannot reorder a
    // load past a store that may alias it). Same bytes.
    uint32_t k = 0;
    for (; k + 8 <= words; k += 8) {
      uint32_t v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = sw[k + j];
#pragma unroll
      for (int j = 0; j < 8; ++j) dw[k + j] = v[j];
    }
    for (; k < words; ++k) dw[k] = sw[k];
#else
    for (uint32_t k = 0; k < words; ++k) dw[k] = sw[k];
#endif
  } else if (words) {
    const auto* sw = reinterpret_cast<const uint32_t*>(s - sh);
#ifndef TC_BREAK_S5C_WIDE_COPY
    const uint32_t bits = 8 * sh;
#else
    const uint32_t bits = 8 * sh + 8; // broken build: shifted one byte too far
#endif
    uint32_t lo = sw[0];
#if defined(TC_LANE_COPY_ILP) && TC_LANE_COPY_ILP
    uint32_t k = 0;
    for (; k + 8 <= words; k += 8) {
      uint32_t v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = sw[k + 1 + j];
      dw[k] = __funnelshift_r(lo, v[0], bits);
#pragma unroll
      for (int j = 1; j < 8; ++j) dw[k + j] = __funnelshift_r(v[j - 1], v[j], bits);
      lo = v[7];
    }
    for (; k < words; ++k) { const uint32_t hi = sw[k + 1]; dw[k] = __funnelshift_r(lo, hi, bits); lo = hi; }
#else
    for (uint32_t k = 0; k < words; ++k) { const uint32_t hi = sw[k + 1]; dw[k] = __funnelshift_r(lo, hi, bits); lo = hi; }
#endif
  }
  d += 4 * words; s += 4 * words;
  for (uint32_t k = 0; k < n % 4; ++k) d[k] = s[k];
}
#endif
// A test envelope, not an adopted Tensor wire protocol. Ethernet / IPv4 / UDP,
// then an 8-byte little-endian sequence and one 64-byte Tensor record.
constexpr uint32_t FRAME_BYTES = 114, STRIDE = 128;
// Buffer size is an allocation choice, not a Tensor message or physical MTU
// limit. Keep the original small fixture while allowing the same SDK adapter
// to transport complete larger frames.
template<uint32_t Bytes> struct alignas(16) PacketBuffer {
  static_assert(Bytes > 0 && Bytes % 16 == 0, "packet stride must preserve alignment");
  uint8_t bytes[Bytes];
};
using Packet = PacketBuffer<STRIDE>;
TC_FN void put16(uint8_t* p, uint32_t v) { p[0] = v >> 8; p[1] = v; }
TC_FN uint32_t get16(const uint8_t* p) { return uint32_t(p[0]) * 256 + p[1]; }
TC_FN void put32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = v >> (24 - 8 * i);
}
TC_FN uint32_t get32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
TC_FN uint16_t ip_checksum(const uint8_t* p) {
  uint32_t s = 0;
  for (int i = 0; i < 20; i += 2) s += get16(p + i);
  while (s >> 16) s = (s & 65535) + (s >> 16);
  return ~s;
}
TC_FN uint64_t sequence(const Packet& p) {
  uint64_t n = 0;
  for (int i = 0; i < 8; ++i) n |= uint64_t(p.bytes[42 + i]) << (i * 8);
  return n;
}
TC_FN void encode(Packet& p, const void* payload, uint64_t seq, uint32_t src, uint32_t dst, bool reply) {
  p = {};
  p.bytes[0] = p.bytes[6] = 2;
  put32(p.bytes + 2, dst); put32(p.bytes + 8, src); put16(p.bytes + 12, 0x800);
  p.bytes[14] = 0x45; put16(p.bytes + 16, 100); p.bytes[22] = 64; p.bytes[23] = 17;
  put32(p.bytes + 26, src); put32(p.bytes + 30, dst);
  put16(p.bytes + 24, ip_checksum(p.bytes + 14));
  put16(p.bytes + 34, reply ? 9000 : 9001); put16(p.bytes + 36, reply ? 9001 : 9000);
  put16(p.bytes + 38, 80); // Fixture uses IPv4's permitted zero UDP checksum.
  for (int i = 0; i < 8; ++i) p.bytes[42 + i] = seq >> (i * 8);
  for (int i = 0; i < 64; ++i) p.bytes[50 + i] = ((const uint8_t*)payload)[i];
}
TC_FN bool decode(const Packet& p, uint32_t len, void* payload, uint64_t seq,
                  uint32_t src, uint32_t dst, bool reply) {
  const auto b = p.bytes;
  if (len != FRAME_BYTES || b[0] != 2 || b[1] != 0 || b[6] != 2 || b[7] != 0 ||
      get32(b + 2) != dst || get32(b + 8) != src ||
      get16(b + 12) != 0x800 || b[14] != 0x45 || b[23] != 17 || get16(b + 20) != 0 ||
      get16(b + 16) != 100 || ip_checksum(b + 14) != 0 ||
      get32(b + 26) != src || get32(b + 30) != dst ||
      get16(b + 34) != (reply ? 9000 : 9001) || get16(b + 36) != (reply ? 9001 : 9000) ||
      get16(b + 38) != 80 || get16(b + 40) != 0 || sequence(p) != seq) return false;
  for (int i = 0; i < 64; ++i) ((uint8_t*)payload)[i] = b[50 + i];
  return true;
}
} // namespace tc::net
