// Worm VM v2's sink entry points on a unified chain (TC_UNIFIED_WORM_VM with TC_WORM_VM; stage 2b,
// docs/worm.md 6.8). Included at the end of core_b_live_sink.cu in place of
// core_b_worm_vm.cuh: the same entry names, on the engine's bank (State::market.worm) instead of a futures market's.
// What differs from core_b_worm_vm.cuh:
// - The opening names no funds or allocations (the stake is the owners' rows' AMBA, STAKE 15; a sub-account allocates
//   itself by its own CONTROL), only the spot section's market id the bank is bound to (listed already or later) and
//   max_tick_compute_units; Core B's default stake rules (TEST_STAKE) or `params` (7 words, core_b_worm_vm.cuh's order);
//   the mark is the section's (never the opening's); the margin is 10,000 (spot takes full margin only).
// - The carried words (coreb CarryWords): units, mark_n 0 (a spot section's mark is a function of its committed sample,
//   no oracle position), margin_bps 10,000. The opening digest binds them as the futures one does
//   (core_b_live_sink/term_end.cuh), and open_carried installs the section into the engine's bank
//   (core_b_live_sink/authority.cuh).
// - The checkpoint layout's state-relative words name the engine's fields (words 3, 4, 7: the bank, its units, its
//   open flag; 5 and 6, the futures mark's oracle position and margin, UINT64_MAX: none). Version 3 (stage 3): six
//   words more (74..79) name the bank's staging table, so the host forms the live manifest head the engine root binds
//   (commitment/unified.cuh engine_worm_fold: the staged parts' ids are in it) from a snapshot.
// Host side (stage 3): worm_vm_host.py (the opening, the carried bank, the leader's ticks), the export's place in a
// unified term end (unified_state.parse), checkpoint_export.vm_section and unified_worm_roots for a unified snapshot.
#pragma once

// out[0] = 0 when taken, else the step that refused; out[1..4] = the manifest head's first 32 bytes.
extern "C" __global__ void tc_live_sink_worm_vm_open(uint32_t market, uint64_t units, const uint64_t* params,
                                                     uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  if (!local.queue) return;                          // after tc_live_sink_init
  out[0] = 2;
  if (local.rows || local.consumed) return;          // before the first range
  out[0] = 3;
  if (!market) return;
  auto& state = live_committed(validator);
  out[0] = 7;
  if (state.market.worm_open) return;                // carried (or opened) already
  out[0] = 6;
  if (params && (!params[0] || !params[5] || params[2] > UINT32_MAX || params[3] > UINT32_MAX ||
                 params[4] > UINT32_MAX || params[6] > UINT32_MAX)) return;
  const auto& g = actor_genesis(validator);
  uni::worm_open(&state.market, market, auth::signing_chain(g.id), units);
  if (params) {
    tc_worm::coreb::StakeParams k = tc_worm::coreb::test_stake();
    k.min_slot_stake = params[0]; k.notional_per_amba = params[1];
    k.levels_base = uint32_t(params[2]); k.levels_step = uint32_t(params[3]); k.levels_max = uint32_t(params[4]);
    k.epoch_ms = params[5]; k.fault_limit = uint32_t(params[6]);
    tc_worm::coreb::set_params(state.market.worm, k);
  }
  uint8_t head[32];
  tc_worm::coreb::manifest_head(state.market.worm, head);
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8; ++i) v |= uint64_t(head[8 * w + i]) << (8 * i);
    out[1 + w] = v;
  }
  out[0] = 0;
}

// core_b_worm_vm.cuh's read, on the engine's bank: out[13] the engine's worm_open, out[14] its units.
extern "C" __global__ void tc_live_sink_worm_vm_read(uint64_t* out, uint32_t light) {
  if (blockIdx.x || threadIdx.x) return;
  const auto& state = live_committed(validator);
  const auto& bank = state.market.worm;
  uint8_t head[32] = {}, sub[32] = {}, carried[32] = {};
  const uint32_t active = tc_worm::coreb::active_count(bank);
  if (!light) {
    tc_worm::coreb::manifest_head(bank, head);
    tc_worm::coreb::carried_head(bank, nullptr, carried);
    if (active) tc_worm::coreb::subroot(bank, auth::worm_vm_blobs(), sub);
  }
  out[0] = active;
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t a = 0, b = 0;
    for (uint32_t i = 0; i < 8; ++i) { a |= uint64_t(head[8 * w + i]) << (8 * i); b |= uint64_t(sub[8 * w + i]) << (8 * i); }
    out[1 + w] = a; out[5 + w] = b;
  }
  out[9] = light ? 0 : tc_worm::coreb::manifest_length(bank);
  uint64_t waiting = 0, due = 0;
  for (uint32_t i = 0; i < bank.n_funds; ++i) {
    const auto& f = bank.funds[i];
    if (!f.unstaking) continue;
    ++waiting;
    const uint64_t e = f.unlock_epoch + 1, ms = bank.params.epoch_ms;
    const uint64_t at = !ms || !e ? UINT64_MAX : e > UINT64_MAX / ms ? UINT64_MAX : e * ms;
    if (!due || at < due) due = at;
  }
  out[10] = waiting; out[11] = due; out[12] = bank.mark_present ? bank.mark : 0;
  out[13] = state.market.worm_open; out[14] = state.market.worm_units;
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t c = 0;
    for (uint32_t i = 0; i < 8; ++i) c |= uint64_t(carried[8 * w + i]) << (8 * i);
    out[15 + w] = c;
  }
  out[19] = auth::worm_vm_blob_used;
}

// Where this chain's worm work is (tc/unified_worm.cuh WormTrace; diagnostics only, docs/worm.md
// 6.8): `mapped` (a host-mapped buffer of uni::WORM_TRACE_WORDS words, or null to keep the current one) becomes the
// trace's mirror, which every later stamp writes; out[0..7] the trace as it is now (seq, stage, kind, position, a, b,
// ns, events), out[8] 1 when a mirror is attached. The host (worm_vm_host.py Stall) attaches one before the first
// range and reads it with no CUDA call while a kernel is stuck; this kernel itself is the reading when the card is not.
extern "C" __global__ void tc_live_sink_worm_vm_trace(uint64_t* mapped, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mapped) uni::worm_trace_host = mapped;
  const auto* w = reinterpret_cast<const volatile uint64_t*>(&uni::worm_trace);
  for (uint32_t i = 0; i < uni::WORM_TRACE_WORDS; ++i) out[i] = w[i];
  out[uni::WORM_TRACE_WORDS] = uni::worm_trace_host != nullptr;
}

// The timing ring (empty on a unified chain: worm/worm_vm_unified.cuh), in core_b_worm_vm.cuh's form.
extern "C" __global__ void tc_live_sink_worm_vm_timing(uint64_t* out, uint32_t capacity) {
  constexpr uint32_t WORDS = sizeof(auth::WormVmTiming) / 8;
  if (blockIdx.x) return;
  if (!threadIdx.x && capacity >= 4) {
    out[0] = 0x31304d49544d5657ull;  // "WVMTIM01"
    out[1] = auth::worm_vm_timing_n; out[2] = auth::WORM_VM_TIMING; out[3] = WORDS;
  }
  const uint64_t* words = reinterpret_cast<const uint64_t*>(auth::worm_vm_timing);
  for (uint32_t i = threadIdx.x; i < auth::WORM_VM_TIMING * WORDS && 4 + i < capacity; i += blockDim.x)
    out[4 + i] = words[i];
}

// The committed bank's v2 section at a term's end (core_b_worm_vm.cuh's export, on the engine's bank and words).
extern "C" __global__ void tc_live_sink_worm_vm_export(uint8_t* out, uint64_t capacity, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  result[0] = result[1] = result[2] = 0;
  const auto& state = live_committed(validator);
  if (!state.market.worm_open) return;
  const tc_worm::coreb::CarryWords words = auth::worm_uni_words(state.market);
  const tc_worm::coreb::Blobs blobs = auth::worm_vm_blobs();
  const uint64_t n = tc_worm::coreb::section_length(state.market.worm, blobs, words, auth::worm_vm_carry_scratch);
  result[0] = n;
  if (!n || n > UINT32_MAX) { result[2] = 1; return; }
  if (!out || capacity < n) return;
  tc_worm::coreb::BufSink sink{out, 0, uint32_t(n), true};
  result[1] = tc_worm::coreb::put_section(sink, state.market.worm, blobs, words, auth::worm_vm_carry_scratch) &&
              sink.fits && sink.len == n;
}

// The checkpoint layout (core_b_worm_vm.cuh's 74 words; state-relative words name the engine's fields, above), version
// 3: then the staging table (checkpoint_export.VM_STAGING_LAYOUT): its place in the bank, its count, its order (slot
// numbers in ascending id order, u32 each), its parts and a part's size (its id is its first 32 bytes), its capacity.
constexpr uint32_t WORM_VM_LAYOUT_WORDS = 80;
extern "C" __global__ void tc_live_sink_worm_vm_layout(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace tc_worm::coreb;
  const auto& s = live_committed(validator);
  const Bank& b = s.market.worm;
  const WormRec& w = b.worms[0];
  const Owned& o = w.orders[0];
  const FundsEntry& f = b.funds[0];
  const AllocEntry& a = b.allocs[0];
  const AmbaEntry& x = b.amba[0];
  const auto rel = [](const void* base, const void* field) {
    return uint64_t(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(base));
  };
  out[0] = 0x313059414c4d5657ull;  // "WVMLAY01"
  out[1] = 3;
  out[2] = sizeof(s);
  out[3] = rel(&s, &s.market.worm); out[4] = rel(&s, &s.market.worm_units); out[5] = UINT64_MAX;
  out[6] = UINT64_MAX; out[7] = rel(&s, &s.market.worm_open);
  out[8] = sizeof(Bank);
  out[9] = rel(&b, b.chain); out[10] = rel(&b, &b.market); out[11] = rel(&b, &b.mark); out[12] = rel(&b, &b.mark_present);
  out[13] = rel(&b, &b.last_tick); out[14] = rel(&b, &b.last_time_ms); out[15] = rel(&b, &b.epoch);
  out[16] = rel(&b, &b.params.min_slot_stake); out[17] = rel(&b, &b.params.notional_per_amba);
  out[18] = rel(&b, &b.params.levels_base); out[19] = rel(&b, &b.params.levels_step);
  out[20] = rel(&b, &b.params.levels_max); out[21] = rel(&b, &b.params.epoch_ms);
  out[22] = rel(&b, &b.params.fault_limit);
  out[23] = rel(&b, b.tape); out[24] = sizeof(b.tape[0]);
  out[25] = rel(&b, &b.n_funds); out[26] = rel(&b, &b.n_allocs); out[27] = rel(&b, &b.n_worms);
  out[28] = rel(&b, b.funds); out[29] = sizeof(f);
  out[30] = rel(&f, &f.owner); out[31] = rel(&f, &f.available); out[32] = rel(&f, &f.unstaking);
  out[33] = rel(&f, &f.unlock_epoch);
  out[34] = rel(&b, b.allocs); out[35] = sizeof(a); out[36] = rel(&a, &a.sub); out[37] = rel(&a, &a.owner);
  out[38] = rel(&b, b.worms); out[39] = sizeof(w);
  out[40] = rel(&w, &w.header); out[41] = rel(&w, &w.owner); out[42] = rel(&w, &w.sub_account);
  out[43] = rel(&w, &w.code_off); out[44] = rel(&w, &w.weights_off); out[45] = rel(&w, &w.state_off);
  out[46] = rel(&w, &w.n_orders); out[47] = rel(&w, &w.basis_lots); out[48] = rel(&w, &w.basis_cost);
  out[49] = rel(&w, &w.faults); out[50] = rel(&w, w.orders);
  out[51] = sizeof(o); out[52] = rel(&o, &o.client); out[53] = rel(&o, &o.side); out[54] = rel(&o, &o.flags);
  out[55] = rel(&o, &o.tick); out[56] = rel(&o, &o.position); out[57] = rel(&o, &o.remaining);
  out[58] = rel(&b, b.state);
  out[59] = WORMS; out[60] = OWNERS; out[61] = ALLOCS; out[62] = WORM_ORDERS; out[63] = STATE_BYTES;
  out[64] = reinterpret_cast<uint64_t>(auth::worm_vm_blob_bytes);
  out[65] = reinterpret_cast<uint64_t>(&auth::worm_vm_blob_used);
  out[66] = TC_WORM_VM_BLOB_BYTES;
  out[67] = UINT64_MAX;
  out[68] = rel(&b, &b.n_amba); out[69] = rel(&b, b.amba); out[70] = sizeof(x);
  out[71] = rel(&x, &x.owner); out[72] = rel(&x, &x.received); out[73] = rel(&x, &x.sent);
  const Staging& st = b.staging;
  out[74] = rel(&b, &st); out[75] = rel(&st, &st.count); out[76] = rel(&st, st.order); out[77] = rel(&st, st.parts);
  out[78] = sizeof(st.parts[0]); out[79] = PARTS;   // (StagedPart's id is its first member: the host reads it there)
}
