// Worm VM v2 row proofs (TC_WORM_VM with TC_CB_ROW_PROOFS; docs/worm.md, "v2 row
// proofs"): the manifest head each v2 leaf bound, kept by position for the leader's proof builder. Included by
// worm_vm_auth.cuh, whose worm_vm_leaf_at (every v2 leaf: a part, REGISTER, CONTROL, a TICK on the scalar path or the
// walk's grid, WORM_FUND) records {position, head} here as it forms the leaf.
//
// An applied v2 row's event leaf binds sha256(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || the manifest
// head after the row) in place of its request id. Neither the reply row nor a TC/api-proof/v2 entry carries that head,
// so the builder (tests/core_b_live_sink/row_proofs_build.cuh) reads it here, binds it, rechecks the row's leaf against
// the receipt the engine formed and, when they agree, writes a TC/api-proof/v3 entry carrying the head
// (tests/core_b_row_proofs.cuh). The head is a preimage of the certified leaf, so a wrong one never proves anything:
// a missing, overwritten or torn entry only leaves the row unproven (UNPROVEN_ROWS).
//
// Not consensus state: outside State, never read by execution, the same whatever a bank does with it. One entry per
// position at (position - 1) % WORM_VM_HEAD_SLOTS, as auth/backup.cuh's backup_cash_table: `position` is cleared first
// and written last, and a reader checks it on both sides of its copy. A position executed again (a discarded private
// range, a bank that runs ahead) writes it again: the last execution's head is what the range's proofs, snapshotted
// right after that execution, read. Four ranges' positions (a range holds at most TC_CB_TERM_LIVE_RECORDS of them,
// its placements included), so a bank running ahead does not reach the entries of a range not yet snapshotted.
#pragma once

namespace tc::auth {

#if TC_CB_ROW_PROOFS
#ifndef TC_WORM_VM_HEAD_SLOTS
#if defined(TC_CB_TERM_LIVE_RECORDS)
#define TC_WORM_VM_HEAD_SLOTS (4u * TC_CB_TERM_LIVE_RECORDS)
#elif defined(TC_HISTORY)
#define TC_WORM_VM_HEAD_SLOTS (4u * TC_HISTORY)
#else
#define TC_WORM_VM_HEAD_SLOTS 32768u
#endif
#endif
constexpr uint32_t WORM_VM_HEAD_SLOTS = TC_WORM_VM_HEAD_SLOTS;
struct WormVmHeadEntry {
  uint64_t position;   // the v2 event's position (a TICK's own, P); 0: free or being written
  uint8_t head[32];    // the manifest head its leaf bound
};
__device__ WormVmHeadEntry worm_vm_head_table[WORM_VM_HEAD_SLOTS];

// worm_vm_leaf_at: the leaf at `position` bound `head`.
TC_FN void worm_vm_head_record(uint64_t position, const uint8_t head[32]) {
  if (!position) return;
  WormVmHeadEntry& e = worm_vm_head_table[(position - 1) % WORM_VM_HEAD_SLOTS];
  *reinterpret_cast<volatile uint64_t*>(&e.position) = 0;
  __threadfence();
  for (uint32_t i = 0; i < 32; ++i) e.head[i] = head[i];
  __threadfence();
  *reinterpret_cast<volatile uint64_t*>(&e.position) = position;
}
// The head the v2 leaf at `position` bound; false when the table holds none for it (never written, or another
// position's since). The caller still checks the leaf it makes with it against the receipt's.
TC_FN bool worm_vm_head_at(uint64_t position, uint8_t out[32]) {
  if (!position) return false;
  const WormVmHeadEntry& e = worm_vm_head_table[(position - 1) % WORM_VM_HEAD_SLOTS];
  if (*reinterpret_cast<const volatile uint64_t*>(&e.position) != position) return false;
  __threadfence();
  uint8_t found[32];
  const volatile uint8_t* from = e.head;
  for (uint32_t i = 0; i < 32; ++i) found[i] = from[i];
  __threadfence();
  if (*reinterpret_cast<const volatile uint64_t*>(&e.position) != position) return false;
  for (uint32_t i = 0; i < 32; ++i) out[i] = found[i];
  return true;
}
#else
TC_FN void worm_vm_head_record(uint64_t, const uint8_t*) {}
#endif

// The kinds whose applied rows (control 0) carry a v2 leaf: WORM_UPLOAD_PART 19, WORM_REGISTER 20, WORM_CONTROL 21,
// WORM_TICK 22 (the leader's row) and WORM_FUND 23 (a bridged AMBA deposit). A paired root's REGISTER or CONTROL that
// only opened its backup context has control AWAITING_BACKUP and a plain control leaf, proven as any other row.
#if TC_UNIFIED_WORM_VM
// A unified chain (docs/worm.md 6.8, stage 3): 19-22 only. Its kind 23 is BRIDGE_IN of AMBA
// into the row (no WORM_FUND), an engine row whose leaf is the engine's (no manifest head is kept for it).
TC_FN bool worm_vm_leaf_kind(uint32_t kind) { return kind >= 19u && kind <= 22u; }
#else
TC_FN bool worm_vm_leaf_kind(uint32_t kind) { return kind >= 19u && kind <= 23u; }
#endif

// The TICK's two leader fields (core_b_external_api_receive.cuh worm_vm_row_write): its number (the header's nonce,
// bytes 80..88) and its leader-stamped time (the body's first 8 bytes, 104..112). A proof of the TICK carries them, so
// its client (the operator, which never had the row's bytes) rebuilds the row (row_proofs.py leader_row_request).
TC_FN void worm_vm_tick_fields(const uint8_t* bytes, uint32_t length, uint64_t& number, uint64_t& time_ms) {
  number = time_ms = 0;
  if (length < 112u) return;
  for (uint32_t i = 8; i-- > 0;) {
    number = number << 8 | bytes[80 + i];
    time_ms = time_ms << 8 | bytes[104 + i];
  }
}

}  // namespace tc::auth
