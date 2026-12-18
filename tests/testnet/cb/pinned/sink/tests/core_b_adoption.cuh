// The adoption record and digest (the unified contract 16.4; slice U7, step A): what both
// sides of the step compute. The spot sink's terminal term end (TC_SPOT_TERMINAL, core_b_spot_adopt.cuh) signs
//   A = H( pad32("amoeba/dev-service/adoption/u1") || U || record )
// where U is 14.5's opening digest of the adopted state, and the unified sink's opening check (TC_UNIFIED, with the
// record handed to tc_live_sink_adoption) recomputes A from the opening it loaded. The record (RECORD_BYTES, one
// predecessor at step A; little-endian):
//   P u64 (1) || market u64 || kind u64 (1: spot) || roots u64 || chain id (32) || terminal genesis (32)
//   || end position u64 || export hash (32: the predecessor's own next-opening digest) || section u64 || slot map u64
//   (0: the identity)
// Plain functions of bytes: no TC_SPOT or TC_UNIFIED type, so both sinks and the host harnesses
// (tests/spot_adopt.cu, tests/unified_term.cu) take the same source; unified_adopt.py is the host's own mirror.
#pragma once

namespace tc::adoption {
constexpr uint32_t RECORD_BYTES = 8 + 3 * 8 + 32 + 32 + 8 + 32 + 2 * 8;   // 152
constexpr uint64_t KIND_SPOT = 1, MAP_IDENTITY = 0;

struct Record {
  uint64_t count, market, kind, roots;
  uint8_t chain[32], genesis[32];
  uint64_t position;
  uint8_t export_hash[32];
  uint64_t section, map;
};

TC_FN void put64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
TC_FN uint64_t get64(const uint8_t* p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i); return v; }
TC_FN void put32b(uint8_t* p, const uint8_t* v) { for (int i = 0; i < 32; ++i) p[i] = v[i]; }
TC_FN bool same32(const uint8_t* a, const uint8_t* b) { uint8_t d = 0; for (int i = 0; i < 32; ++i) d |= a[i] ^ b[i]; return !d; }

TC_FN void write_record(uint8_t out[RECORD_BYTES], const Record& r) {
  put64(out, r.count); put64(out + 8, r.market); put64(out + 16, r.kind); put64(out + 24, r.roots);
  put32b(out + 32, r.chain); put32b(out + 64, r.genesis); put64(out + 96, r.position);
  put32b(out + 104, r.export_hash); put64(out + 136, r.section); put64(out + 144, r.map);
}
// The record's fields from its bytes: false unless exactly RECORD_BYTES with one predecessor (step A's form; step B's
// merged record is not this one).
TC_FN bool read_record(const uint8_t* in, uint64_t bytes, Record& r) {
  if (!in || bytes != RECORD_BYTES) return false;
  r.count = get64(in); r.market = get64(in + 8); r.kind = get64(in + 16); r.roots = get64(in + 24);
  for (int i = 0; i < 32; ++i) { r.chain[i] = in[32 + i]; r.genesis[i] = in[64 + i]; r.export_hash[i] = in[104 + i]; }
  r.position = get64(in + 96); r.section = get64(in + 136); r.map = get64(in + 144);
  return r.count == 1;
}
// A = H(pad32("amoeba/dev-service/adoption/u1") || U || record)
TC_FN void wrap(const uint8_t u[32], const uint8_t record[RECORD_BYTES], uint8_t out[32]) {
  uint8_t domain[32];
  {
    const char text[] = "amoeba/dev-service/adoption/u1";
    for (uint32_t i = 0; i < 32; ++i) domain[i] = i < sizeof(text) - 1 ? uint8_t(text[i]) : 0;
  }
  Sha256 h; sha_init(&h);
  sha_update(&h, domain, 32); sha_update(&h, u, 32); sha_update(&h, record, RECORD_BYTES);
  sha_final(&h, out);
}
// The record against the opening it is loaded with and that opening's proof (16.4, reason 14): one spot predecessor
// of this chain (its chain id the opening's chain field), the proof's previous genesis and end position, this build's
// MARKET and roots, its book in the section MARKET, the identity slot map. The section's own shape (the opening's only
// live entry, spot, slot 0, executed the engine's) is the unified sink's check beside this one.
TC_FN bool record_matches(const Record& r, uint32_t market, uint32_t roots, const uint8_t chain[32],
                          const uint8_t previous_genesis[32], uint64_t position) {
  return r.count == 1 && r.kind == KIND_SPOT && r.market == market && r.section == market && r.roots == roots &&
         r.map == MAP_IDENTITY && same32(r.chain, chain) && same32(r.genesis, previous_genesis) &&
#ifdef TC_BREAK_ADOPT_RECORD_END
         true;   // Broken build: the end position is not checked.
#else
         r.position == position;
#endif
}
}  // namespace tc::adoption
