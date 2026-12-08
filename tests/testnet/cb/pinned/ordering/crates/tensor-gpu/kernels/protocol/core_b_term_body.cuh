#pragma once
#if defined(TC_CB_TERM_SHADOW_BODY) && TC_CB_TERM_SHADOW_BODY
#include "actor.cuh"
#include "core_b_term_prefix.cuh"

#if !TC_BATCH_WIRE || !TC_CORE_B_AVAIL || !TC_PROPOSAL_FRAGMENTS
#error "term held bodies require the verified batch store and proposal record hashes"
#endif

namespace tc::consensus::coreb::term_body {

// Local decoded descriptors. An optional pledge is the existing signed batch
// availability message; it is independent of the term's ordered-record root.
struct Origin { uint8_t message[batch::ROOT_MESSAGE], signature[64]; };
struct Part {
  uint8_t root[32]; uint32_t admitted, bytes, from, count;
};
struct HeldPart { Part part; uint32_t slot, has_origin; uint64_t generation; Origin origin; };
struct Retained {
  uint32_t valid, owner, parts;
  TermRange range;
  HeldPart held[batch::WIRE_RUNS];
};
struct Tree { uint32_t count; uint8_t roots[32][32]; };

TC_FN bool add_subtree(Tree& t, unsigned level, const uint8_t root[32]) {
  const uint32_t width = uint32_t(1) << level;
  if ((t.count & (width - 1)) || width > UINT32_MAX - t.count) return false;
  uint8_t right[32]; copy32(right, root);
  while ((t.count >> level) & 1u) {
    uint8_t joined[32]; proposal::hash_pair(t.roots[level], right, joined);
    copy32(right, joined); ++level;
  }
  copy32(t.roots[level], right); t.count += width;
  return true;
}
TC_FN void finish_tree(const Tree& t, uint8_t out[32]) {
  bool present = false;
  for (uint32_t level = 0; level < 32; ++level) if ((t.count >> level) & 1u) {
    if (!present) { copy32(out, t.roots[level]); present = true; }
    else { uint8_t joined[32]; proposal::hash_pair(t.roots[level], out, joined); copy32(out, joined); }
  }
}
TC_FN bool append(Tree& t, const batch::Entry& e, const Part& p) {
  // Full aligned power-of-two batches use the root already checked by the
  // wire job. A partial or unaligned run uses the same verified record leaves.
  if (!p.from && p.count == p.admitted && !(p.count & (p.count - 1)) && !(t.count & (p.count - 1)))
    return add_subtree(t, 31u - __clz(p.count), e.root);
  for (uint32_t i = 0; i < p.count; ++i)
    if (!add_subtree(t, 0, e.leaves[p.from + i])) return false;
  return true;
}

template<uint32_t N>
TC_FN bool verifies_origin(const Committee<N>& c, uint32_t market, const Part& p, const Origin& origin,
                           CryptoScratch& crypto) {
  const uint8_t domain[32] = TC_BATCH_AVAIL_DOMAIN;
  const auto* m = origin.message; const uint32_t signer = auth::read32(m + 68);
  if (!p.admitted || !term_fixed_authority(c) || !equal(m, domain, 32) || !equal(m + 32, c.genesis, 32) ||
      auth::read32(m + 64) != market || signer >= N || !c.weights[signer] ||
      !hot_granted(c, signer, HOT_RECEIPTS) || !hot_permits(HOT_RECEIPTS, m, batch::ROOT_MESSAGE) ||
      auth::read64(m + 88) != p.admitted || !equal(m + 104, p.root, 32) ||
      auth::read64(m + 80) > UINT64_MAX - (p.admitted - 1)) return false;
  return hot_vote_signature_valid(c.hot[signer], c.hot_tables[signer], m, batch::ROOT_MESSAGE, origin.signature, crypto);
}

TC_FN bool matches(const batch::Entry& e, const Part& p) {
  return e.state == batch::W_HELD && (e.kind == batch::BODY_CLIENT || e.kind == batch::BODY_KEPT) &&
         e.admitted == p.admitted && e.kept_bytes == p.bytes && equal(e.root, p.root, 32);
}
TC_FN bool pinned(const Retained& r, const HeldPart& part) {
  if (r.owner >= batch::WIRE_IDS || part.slot >= batch::WIRE_SLOTS) return false;
  const auto& e = batch::tc_wire[r.owner][part.slot];
  return e.generation == part.generation && e.pins && matches(e, part.part);
}

// The actor which owns the store serializes acquire/release with slot reuse,
// as it does for ref_hold. An obsolete generation never decrements a new pin.
TC_FN bool release(Retained& r) {
  bool valid = true;
  for (uint32_t i = 0; i < r.parts; ++i) {
    const auto& p = r.held[i];
    if (r.owner >= batch::WIRE_IDS || p.slot >= batch::WIRE_SLOTS) { valid = false; continue; }
    auto& e = batch::tc_wire[r.owner][p.slot];
    if (e.generation != p.generation || !e.pins) { valid = false; continue; }
    if (!matches(e, p.part)) valid = false;
    --e.pins;
  }
  r.valid = 0; r.parts = 0; return valid;
}

// A successful pin is provisional. Only a checked order root makes it valid.
template<uint32_t N>
__device__ __noinline__ bool pin_parts(const Committee<N>& committee, uint32_t market, uint32_t owner, uint64_t term,
                                       const TermAnchor& parent, const TermRange& range, const Part* parts,
                                       const Origin* const* origins, uint32_t n, Retained& out, CryptoScratch& crypto) {
  if (out.valid || out.parts || !parts || !n || n > batch::WIRE_RUNS || owner >= batch::WIRE_IDS ||
      owner >= N || !term_fixed_authority(committee) || range.term != term ||
      range.end <= range.begin || range.end - range.begin > UINT32_MAX) return false;
  TermAnchor tip;
  if (!term_range_anchor(committee.genesis, market, parent, range, tip)) return false;
  const uint32_t orders = uint32_t(range.end - range.begin);
  uint32_t pinned_orders = 0;
  out.owner = owner;
  for (uint32_t i = 0; i < n; ++i) {
    const auto& p = parts[i];
    if (!p.count || !p.admitted || p.admitted > batch::MAX || p.from >= p.admitted ||
        p.count > p.admitted - p.from || p.count > orders - pinned_orders ||
        p.bytes < uint64_t(p.admitted) * (4 + proposal::REQUEST_MIN) ||
        p.bytes > uint64_t(p.admitted) * (4 + proposal::REQUEST_MAX)) break;
    const Origin* origin = origins ? origins[i] : nullptr;
    if (origin && !verifies_origin(committee, market, p, *origin, crypto)) break;
    const uint32_t slot = batch::ref_entry(owner, p.root, p.admitted, p.bytes);
    if (slot >= batch::WIRE_SLOTS) break;
    auto& e = batch::tc_wire[owner][slot];
    if (!matches(e, p) || e.pins == UINT32_MAX) break;
    auto& h = out.held[out.parts++]; h.part = p; h.slot = slot; h.generation = e.generation;
    h.has_origin = origin != nullptr; if (origin) h.origin = *origin;
    ++e.pins;
    pinned_orders += p.count;
  }
  if (out.parts == n && pinned_orders == orders) { out.range = range; return true; }
  release(out); return false;
}

template<uint32_t N>
__device__ __noinline__ bool acquire(const Committee<N>& committee, uint32_t market, uint32_t owner, uint64_t term,
                                     const TermAnchor& parent, const TermRange& range, const Part* parts,
                                     const Origin* const* origins, uint32_t n, Retained& out, Tree& tree,
                                     CryptoScratch& crypto) {
  if (!pin_parts(committee, market, owner, term, parent, range, parts, origins, n, out, crypto)) return false;
  const auto& first = out.held[0];
  const auto& entry = batch::tc_wire[owner][first.slot];
  if (out.parts == 1 && entry.kind == batch::BODY_KEPT && !first.part.from &&
      first.part.count == first.part.admitted) {
    // The verified body already commits to every leaf in this order range.
    if (equal(entry.root, range.orders, 32)) {
      out.valid = 1;
      return true;
    }
    release(out);
    return false;
  }
  tree.count = 0;
  for (uint32_t i = 0; i < out.parts; ++i) {
    const auto& h = out.held[i];
    if (!append(tree, batch::tc_wire[owner][h.slot], h.part)) { release(out); return false; }
  }
  uint8_t root[32]; finish_tree(tree, root);
  if (equal(root, range.orders, 32)) { out.valid = 1; return true; }
  release(out); return false;
}

// The seal is valid for the lifetime of this owner-held pin set. The writer
// keeps it pinned through body use or handoff to a recoverable archive.
TC_FN bool seal(const Retained& held, const TermRange& range, TermOrderSeal& out) {
  out = {};
  if (!held.valid || !held.parts || held.parts > batch::WIRE_RUNS || held.range.term != range.term ||
      held.range.begin != range.begin || held.range.end != range.end ||
      !equal(held.range.parent, range.parent, 32) || !equal(held.range.orders, range.orders, 32)) return false;
  for (uint32_t i = 0; i < held.parts; ++i) if (!pinned(held, held.held[i])) return false;
  out.orders = uint32_t(range.end - range.begin); copy32(out.root, range.orders); return true;
}

struct Record {
  const uint8_t* encoded; uint32_t length; // length-prefixed signed request, including its four-byte prefix
  const Origin* origin; uint64_t number, slot_base, local_slot; bool has_local_slot;
};
TC_FN bool record(const Retained& held, uint32_t part, uint32_t index, Record& out) {
  out = {};
  if (!held.valid || part >= held.parts) return false;
  const auto& h = held.held[part];
  if (index >= h.part.count || !pinned(held, h)) return false;
  const auto& e = batch::tc_wire[held.owner][h.slot]; const uint32_t p = h.part.from + index;
  const uint32_t k = e.kept[p];
  const uint8_t* body = e.data();
  const uint32_t capacity = body == e.body ? batch::WIRE_BYTES : batch::WIRE_BODY_CAPACITY;
  if (!e.count || e.count > batch::MAX || k >= e.count || e.total < batch::BODY_HEAD || e.total > capacity ||
      auth::read32(body) != e.kind || auth::read32(body + 4) != e.count) return false;
  const uint64_t head = batch::BODY_HEAD + uint64_t(e.count) * (e.kind == batch::BODY_KEPT ? 8 : 4);
  if (head > e.total) return false;
  const uint32_t off = auth::read32(body + batch::BODY_HEAD + 4 * k);
  const uint32_t end = k + 1 == e.count ? e.total : auth::read32(body + batch::BODY_HEAD + 4 * (k + 1));
  if (off < head || end > e.total || off > end || end - off < 4) return false;
  const uint32_t length = auth::read32(body + off);
  if (length < proposal::REQUEST_MIN || length > proposal::REQUEST_MAX || length != end - off - 4) return false;
  out.encoded = body + off; out.length = end - off;
  if (h.has_origin) {
    const auto* m = h.origin.message;
    out.origin = &h.origin; out.number = auth::read64(m + 80) + p; out.slot_base = auth::read64(m + 96);
    // A fetched BODY_KEPT's original-index table is uncommitted by this
    // pledge. Only the origin's own checked admission supplies a local slot.
    if (e.kind == batch::BODY_CLIENT && auth::read32(m + 68) == held.owner &&
        e.number_base == auth::read64(m + 80) && e.slot_base == out.slot_base && k <= UINT64_MAX - out.slot_base) {
      out.local_slot = out.slot_base + k; out.has_local_slot = true;
    }
  }
  return true;
}
} // namespace tc::consensus::coreb::term_body
#endif
