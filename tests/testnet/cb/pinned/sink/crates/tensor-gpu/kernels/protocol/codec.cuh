#pragma once
#include "hotstuff.cuh"
#if defined(TC_LANE_WIRE_COPY) && TC_LANE_WIRE_COPY
#include "../net/packet.cuh"
#if !TC_S5C_WIDE_COPY
#error "TC_LANE_WIRE_COPY uses net::wide_copy (TC_S5C_WIDE_COPY)"
#endif
#endif

namespace tc::consensus::wire {
// Network/persistent records use explicit byte encodings, never C++ object
// layouts or padding. Parsing fails atomically at the caller's scratch object.
struct Writer {
  uint8_t* data; uint32_t capacity, used; bool ok;
  TC_FN void bytes(const uint8_t* p, uint32_t n) {
    if (!ok || n > capacity-used) { ok = false; return; }
#if defined(TC_LANE_WIRE_COPY) && TC_LANE_WIRE_COPY
    // Long fields copied by words (the same bytes).
    if (n >= 16 && (p + n <= data + used || data + used + n <= p)) { net::wide_copy(data+used, p, n); used += n; return; }  // never overlapping
#endif
    for (unsigned i = 0; i < n; ++i) data[used+i] = p[i]; used += n;
  }
  TC_FN void u32(uint32_t v) { uint8_t b[4]; auth::write32(b, v); bytes(b, 4); }
  TC_FN void u64(uint64_t v) { uint8_t b[8]; auth::write64(b, v); bytes(b, 8); }
};
struct Reader {
  const uint8_t* data; uint32_t size, used; bool ok;
  TC_FN void bytes(uint8_t* p, uint32_t n) {
    if (!ok || n > size-used) { ok = false; return; }
#if defined(TC_LANE_WIRE_COPY) && TC_LANE_WIRE_COPY
    if (n >= 16 && (data + used + n <= p || p + n <= data + used)) { net::wide_copy(p, data+used, n); used += n; return; }  // never overlapping
#endif
    for (unsigned i = 0; i < n; ++i) p[i] = data[used+i]; used += n;
  }
  TC_FN uint32_t u32() { uint8_t b[4] = {}; bytes(b, 4); return auth::read32(b); }
  TC_FN uint64_t u64() { uint8_t b[8] = {}; bytes(b, 8); return auth::read64(b); }
  TC_FN bool end() const { return ok && used == size; }
};
TC_FN void encode(Writer& w, const Statement& s) {
  w.u32(s.market); w.u32(s.phase); w.u64(s.view); w.bytes(s.node, 32); w.bytes(s.justify, 32);
}
TC_FN void decode(Reader& r, Statement& s) {
  s.market = r.u32(); s.phase = r.u32(); s.view = r.u64(); r.bytes(s.node, 32); r.bytes(s.justify, 32);
}
TC_FN void encode(Writer& w, const Signature& s) {
  if (s.length < 2 || s.length > sizeof(s.bytes)) { w.ok = false; return; }
  w.u32(s.signer); w.u32(s.length); w.bytes(s.bytes, s.length);
}
TC_FN void decode(Reader& r, Signature& s) {
  s = {}; s.signer = r.u32(); s.length = r.u32();
  if (s.length < 2 || s.length > sizeof(s.bytes)) { r.ok = false; return; }
  r.bytes(s.bytes, s.length);
}
TC_FN void encode(Writer& w, const Vote& v) { encode(w, v.statement); encode(w, v.signature); }
TC_FN void decode(Reader& r, Vote& v) { decode(r, v.statement); decode(r, v.signature); }
template<uint32_t N> TC_FN void encode(Writer& w, const Certificate<N>& q) {
  if (q.count > N) { w.ok = false; return; }
  encode(w, q.statement); w.u32(q.count);
  for (unsigned i = 0; i < q.count; ++i) encode(w, q.signatures[i]);
}
template<uint32_t N> TC_FN void decode(Reader& r, Certificate<N>& q) {
  q = {}; decode(r, q.statement); q.count = r.u32();
  if (q.count > N) { r.ok = false; return; }
  for (unsigned i = 0; i < q.count; ++i) decode(r, q.signatures[i]);
}
TC_FN void encode(Writer& w, const Node& n) {
  // `sunset` last, so the fields before it keep the offsets every reader of
  // public wire bytes knows (the network fixtures read the view at +4).
  w.u32(n.market); w.u64(n.view); w.u64(n.position);
  w.bytes(n.parent, 32); w.bytes(n.history, 32); w.bytes(n.state, 32); w.bytes(n.id, 32); w.u32(n.sunset);
#if TC_MAKER_SLOTS
  // The slot section's hash (bound in the id), after `sunset`.
  w.bytes(n.slots, 32);
#endif
#if TC_NODISK
  // A fresh fast key the node admits (section 18), bound in the id.
  w.u32(n.key_validator); w.u32(n.key_epoch); w.u64(n.key_purposes); w.bytes(n.key_pub, 32);
#endif
#if TC_NODE_TIME
  w.u64(n.time);  // agreed time, last of all
#endif
}
TC_FN void decode(Reader& r, Node& n) {
  n = {}; n.market = r.u32(); n.view = r.u64(); n.position = r.u64();
  r.bytes(n.parent, 32); r.bytes(n.history, 32); r.bytes(n.state, 32); r.bytes(n.id, 32); n.sunset = r.u32();
#if TC_MAKER_SLOTS
  r.bytes(n.slots, 32);
#endif
#if TC_NODISK
  n.key_validator = r.u32(); n.key_epoch = r.u32(); n.key_purposes = r.u64(); r.bytes(n.key_pub, 32);
#endif
#if TC_NODE_TIME
  n.time = r.u64();
#endif
}
TC_FN void encode(Writer& w, const auth::Request& request) {
  if (request.length > sizeof(request.bytes)) { w.ok = false; return; }
  w.u32(request.length); w.bytes(request.bytes, request.length);
}
TC_FN void decode(Reader& r, auth::Request& request) {
  request = {}; request.length = r.u32();
  if (request.length > sizeof(request.bytes)) { r.ok = false; return; }
  r.bytes(request.bytes, request.length);
}
template<uint32_t N> TC_FN void encode(Writer& w, const NewView<N>& n) { encode(w, n.report); encode(w, n.high); }
template<uint32_t N> TC_FN void decode(Reader& r, NewView<N>& n) { decode(r, n.report); decode(r, n.high); }
} // namespace tc::consensus::wire
