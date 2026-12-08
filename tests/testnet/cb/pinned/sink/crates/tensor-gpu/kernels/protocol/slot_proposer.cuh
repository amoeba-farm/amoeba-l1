// Maker slots, the proposer's side (spec 2 sections 4.4 and 5.3); slots on only.
// At a node's start the leader reads every slot's mailbox and builds the node's
// slot section from the outputs it has not included yet. Nothing here is
// consensus: followers, replay and catch-up never read a mailbox; they apply
// the section the node records (auth::apply_section through admit).
#pragma once
#include "auth.cuh"

namespace tc::consensus {
// One slot's mailbox, written by the model side (tensor/slots/slots_runtime.cu,
// `Mailbox`, byte for byte): seq odd while writing; bids at quotes[0..7],
// asks at quotes[8..15], level by level; digest: the output's output_digest
// (Q7, SHA-256 of the head's raw output), recorded in the entry for audits.
struct SlotMailboxQuote { uint16_t price, pad; uint32_t size; };
struct SlotMailbox {
  uint64_t seq, model, input_position, input_time;
  uint8_t withdraw, levels, pad[6];
  SlotMailboxQuote quotes[2 * slots::MAX_LEVELS];
  uint8_t digest[slots::OUTPUT_DIGEST_BYTES];
};
static_assert(sizeof(SlotMailbox) == 200, "the model runtime's Mailbox");
// The proposer's own bookkeeping: where the mailboxes are (device memory the
// model side writes; null: no engine, every section empty) and the last
// sequence it included for each slot.
struct SlotProposer {
  const SlotMailbox* mailboxes;
  uint32_t count, pad;
  uint64_t included[slots::SLOT_BANK];
  uint64_t reads, torn, entries;   // diagnostics: mailbox reads, reads refused (odd or changed), entries built
  uint64_t skipped, forgotten;     // entries left for a later node: no room under the cap; entries of dropped sections forgotten
  // Diagnostics (record 9.8 exercised): entries forgotten because their
  // proposal lost its view (actor_settle); the last forgotten output (slot,
  // sequence); outputs included again after they were forgotten.
  uint64_t forgotten_lost, forgot_slot, forgot_seq, reincluded;
  // Diagnostic: proposals stored from the network whose section has an entry (actor.cuh).
  uint64_t stored_sections_nonempty, stored_pad;
};
TC_FN void slot_proposer_init(SlotProposer& p) {
  p.mailboxes = nullptr; p.count = p.pad = 0;
  for (uint32_t i = 0; i < slots::SLOT_BANK; ++i) p.included[i] = 0;
  p.reads = p.torn = p.entries = 0; p.skipped = p.forgotten = 0;
  p.forgotten_lost = p.forgot_slot = p.forgot_seq = p.reincluded = 0;
  p.stored_sections_nonempty = p.stored_pad = 0;
}
// A finished output of one slot, read as the spec's seqlock reader: seq even
// and the same before and after the copy. Out of line, its copy is the
// caller's (no stack buffer here: the compiler hazard, slots/bank.cuh).
static __device__ __noinline__ bool slot_mailbox_read(const SlotMailbox* box, SlotMailbox& out) {
  const volatile SlotMailbox* v = box;
  const uint64_t before = v->seq;
  if (before & 1) return false;
  __threadfence();
  out.seq = before; out.model = v->model; out.input_position = v->input_position; out.input_time = v->input_time;
  out.withdraw = v->withdraw; out.levels = v->levels;
  for (uint32_t i = 0; i < 2 * slots::MAX_LEVELS; ++i) { out.quotes[i].price = v->quotes[i].price; out.quotes[i].size = v->quotes[i].size; }
  for (uint32_t i = 0; i < slots::OUTPUT_DIGEST_BYTES; ++i) out.digest[i] = v->digest[i];
  __threadfence();
  return v->seq == before;
}
// The section of a node whose stream starts from `parent` (the parent's final
// state): an entry for every slot with an owner and an active model whose
// mailbox holds a finished output newer than the last included, made from the
// active model hash, read before the parent's position. Entries ascend by slot.
// `out` holds slots::SECTION_MAX_BYTES; returns the section's length (2 when
// empty). `scratch`: one mailbox copy, the caller's (device memory). `cap`:
// the most bytes the section may take (the room its command leaves in a
// journal record and a message); an entry that would pass it is left out and
// not marked included, so it waits for the next node (as a torn read does).
// `skipped` counts those.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ uint32_t slot_section_build(SlotProposer& p, const auth::State<R,S,H>& parent,
                                                         uint8_t* out, SlotMailbox& scratch,
                                                         uint32_t cap = slots::SECTION_MAX_BYTES) {
  if (cap > slots::SECTION_MAX_BYTES) cap = slots::SECTION_MAX_BYTES;
  auto w = slots::writer(nullptr, out, slots::SECTION_MAX_BYTES);
  slots::put16(w, 0);
  uint32_t count = 0;
#if TC_SETTLEMENT
  // A Closed or Final market takes only the empty section (auth::apply_section).
  const uint32_t n = p.mailboxes && parent.settle.record.phase == settle::PHASE_OPEN ?
                     (p.count < slots::SLOT_BANK ? p.count : slots::SLOT_BANK) : 0;
#else
  const uint32_t n = p.mailboxes ? (p.count < slots::SLOT_BANK ? p.count : slots::SLOT_BANK) : 0;
#endif
  for (uint32_t slot = 0; slot < n; ++slot) {
    const auto& rec = parent.bank.slots[slot];
    if (rec.owner == slots::NO_OWNER || slots::ld64(rec.model) == 0) continue;
    ++p.reads;
    if (!slot_mailbox_read(p.mailboxes + slot, scratch)) { ++p.torn; continue; }
    if (scratch.seq == 0 || scratch.seq <= p.included[slot] || scratch.model != slots::ld64(rec.model) ||
        scratch.levels > slots::MAX_LEVELS || scratch.input_position > parent.market.executed) continue;
    if (w.at + slots::ENTRY_HEAD + 2 * scratch.levels * slots::QUOTE_BYTES > cap) { ++p.skipped; continue; }
    slots::put16(w, uint16_t(slot)); slots::put8(w, scratch.withdraw ? slots::ENTRY_WITHDRAW : 0);
    slots::put8(w, scratch.levels);
    for (uint32_t i = 0; i < 8; ++i) slots::put8(w, rec.model[i]);
    slots::put64(w, scratch.input_position); slots::put64(w, scratch.input_time); slots::put64(w, scratch.seq);
    // output_digest (Q7): as the engine published it with this output.
    for (uint32_t i = 0; i < slots::OUTPUT_DIGEST_BYTES; ++i) slots::put8(w, scratch.digest[i]);
    for (uint32_t side = 0; side < 2; ++side)
      for (uint32_t level = 0; level < scratch.levels; ++level) {
        const auto& q = scratch.quotes[side * slots::MAX_LEVELS + level];
        slots::put16(w, q.price); slots::put32(w, q.size);
      }
    if (p.forgot_seq && slot == p.forgot_slot && scratch.seq == p.forgot_seq) { ++p.reincluded; p.forgot_seq = 0; }
    p.included[slot] = scratch.seq; ++count; ++p.entries;
  }
  out[0] = uint8_t(count); out[1] = uint8_t(count >> 8);
  return w.overflow ? 0 : uint32_t(w.at);
}
// A built section that will not be proposed (its stream was dropped): each of
// its entries whose output is still the last included for its slot is
// forgotten (included = its sequence - 1), so the next build takes that output
// again if the mailbox still holds it. A section that was proposed is kept.
static __device__ __noinline__ void slot_proposer_forget(SlotProposer& p, const uint8_t* section, uint32_t len, bool lost = false) {
  if (len < 2) return;
  const uint32_t count = slots::ld16(section);
  uint32_t at = 2;
  for (uint32_t n = 0; n < count && at + slots::ENTRY_HEAD <= len; ++n) {
    const uint8_t* e = section + at;
    const uint32_t slot = slots::ld16(e), levels = e[3];
    const uint64_t seq = slots::ld64(e + 28);
    if (slot < slots::SLOT_BANK && seq && p.included[slot] == seq) {
      p.included[slot] = seq - 1; ++p.forgotten;
      if (lost) { ++p.forgotten_lost; p.forgot_slot = slot; p.forgot_seq = seq; }
    }
    at += slots::ENTRY_HEAD + 2 * slots::QUOTE_BYTES * levels;
  }
}
} // namespace tc::consensus
