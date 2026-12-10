// Worm VM v2's opening in the live sink (TC_WORM_VM; crates/tensor-gpu/worm/worm_vm_auth.cuh). Included at the end of
// core_b_live_sink.cu. Core B keeps no AMBA balance and no account hierarchy, so a market's v2 opening names, as its
// genesis does for collateral: the owners' worm-stake funds (AMBA atomic units), the trading sub-accounts allocated to
// each owner, and the market's v2 parameters (max_tick_compute_units, initial_margin_bps). Every validator calls
// tc_live_sink_worm_vm_open with the same lists, in the same order, after tc_live_sink_init and before its first range,
// so every committed state holds the same bank (as tc_live_sink_worm_assign does for the guard). Where the funds come
// from on the chain (an AMBA import) is not decided yet; nothing here moves AMBA anywhere else. The stake rules
// (coreb StakeParams: slot minimum, notional per AMBA, quote levels, epoch, fault limit) are the opening's too:
// `params` = 7 words in that order (min_slot_stake, notional_per_amba, levels_base, levels_step, levels_max, epoch_ms,
// fault_limit), or null for TEST_STAKE (the minimum chosen on 7 December and test values for the rest).
// `mark` (TEST, a chain without an oracle): the opening's oracle mark, a tick in 1..1022, as a carried term's state
// would hold it; 0 leaves the bank without one until the first accepted oracle import (a TICK refuses NO_MARK).
// A term that carries a bank (Slice 3: its opening's section, installed by open_carried in tc_live_sink_init) is opened
// already: this kernel then refuses (step 7) and the bank stays the carried one (worm_vm_host.py open_bank skips it).
#pragma once

// out[0] = 0 when taken, else the step that refused; out[1..4] = the manifest head's first 32 bytes.
extern "C" __global__ void tc_live_sink_worm_vm_open(const uint32_t* owners, const uint64_t* funds, uint32_t n_funds,
                                                     const uint32_t* subs, const uint32_t* sub_owners, uint32_t n_allocs,
                                                     uint64_t units, uint32_t margin_bps, const uint64_t* params,
                                                     uint32_t mark, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 1;
  if (!local.queue) return;                          // after tc_live_sink_init
  out[0] = 2;
  if (local.rows || local.consumed) return;          // before the first range
  out[0] = 3;
  if (!margin_bps || margin_bps > 10000 || mark > 1022) return;
  auto& state = live_committed(validator);
  out[0] = 7;
  if (state.worm_vm_open) return;                    // carried (or opened) already
  const auto& g = actor_genesis(validator);
  tc_worm::coreb::init(state.worm_vm, auth::signing_chain(g.id), state.market.market);
  if (params) {
    out[0] = 6;
    // A slot minimum and an epoch of zero are no rules (an epoch of 0 would never unlock withdrawn stake).
    if (!params[0] || !params[5] || params[2] > UINT32_MAX || params[3] > UINT32_MAX || params[4] > UINT32_MAX ||
        params[6] > UINT32_MAX) return;
    tc_worm::coreb::StakeParams k = tc_worm::coreb::test_stake();
    k.min_slot_stake = params[0]; k.notional_per_amba = params[1];
    k.levels_base = uint32_t(params[2]); k.levels_step = uint32_t(params[3]); k.levels_max = uint32_t(params[4]);
    k.epoch_ms = params[5]; k.fault_limit = uint32_t(params[6]);
    tc_worm::coreb::set_params(state.worm_vm, k);
  }
  for (uint32_t i = 0; i < n_funds; ++i) {
    out[0] = 4;
    if (owners[i] >= ACCOUNTS || tc_worm::coreb::set_funds(state.worm_vm, owners[i], funds[i]).cls) return;
  }
  for (uint32_t i = 0; i < n_allocs; ++i) {
    out[0] = 5;
    if (subs[i] >= ACCOUNTS || sub_owners[i] >= ACCOUNTS || subs[i] == sub_owners[i] ||
        tc_worm::coreb::set_alloc(state.worm_vm, subs[i], sub_owners[i]).cls) return;
  }
  if (mark) tc_worm::coreb::set_mark(state.worm_vm, uint16_t(mark), true);
  state.worm_vm_units = units;
  state.worm_vm_margin_bps = margin_bps;
  state.worm_vm_open = 1;
  uint8_t head[32];
  tc_worm::coreb::manifest_head(state.worm_vm, head);
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8; ++i) v |= uint64_t(head[8 * w + i]) << (8 * i);
    out[1 + w] = v;
  }
  out[0] = 0;
}

// The bank's manifest head, active count and subroot (tests and the gateway's checks): out[0] = active count,
// out[1..4] the manifest head, out[5..8] the subroot (zero when none is active), out[9] the manifest's length.
// What a tick would do (the leader's driver arms its idle ticks from it: worm_vm_host.py Arm): out[10] the owners with
// withdrawn stake waiting, out[11] the earliest leader-stamped time (ms) from which a TICK releases some of it (its
// epoch ended: coreb releasable; 0 none waiting), out[12] the bank's mark (a tick; 0 none: a TICK with a worm active is
// refused). `light` skips the hashes (out[1..9] zero): a few loads, for a look every turn.
// Slice 3 (recovery): out[13] whether the bank is opened (state.worm_vm_open: fresh or carried), out[14] the market's
// max_tick_compute_units, out[15..18] the carried manifest head (coreb carried_head with the bank's own chain: no
// staged part, no open tick group: what a checkpoint or a term end exports and the next opening installs; zero when
// light), out[19] the blob arena's bytes in use.
extern "C" __global__ void tc_live_sink_worm_vm_read(uint64_t* out, uint32_t light) {
  if (blockIdx.x || threadIdx.x) return;
  const auto& state = live_committed(validator);
  const auto& bank = state.worm_vm;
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
    // releasable at epoch e > unlock_epoch, e = time_ms / epoch_ms: from (unlock_epoch + 1) x epoch_ms on (saturating)
    const uint64_t e = f.unlock_epoch + 1, ms = bank.params.epoch_ms;
    const uint64_t at = !ms || !e ? UINT64_MAX : e > UINT64_MAX / ms ? UINT64_MAX : e * ms;
    if (!due || at < due) due = at;
  }
  out[10] = waiting; out[11] = due; out[12] = bank.mark_present ? bank.mark : 0;
  out[13] = state.worm_vm_open; out[14] = state.worm_vm_units;
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t c = 0;
    for (uint32_t i = 0; i < 8; ++i) c |= uint64_t(carried[8 * w + i]) << (8 * i);
    out[15 + w] = c;
  }
  out[19] = auth::worm_vm_blob_used;
}

// Latency evidence (TEST; worm_vm_auth.cuh WormVmTiming, worm_vm_host.py Watch with TC_TERM_WORM_VM_TIMING=1): out[0]
// "WVMTIM01", out[1] the ticks timed so far (the ring keeps the last out[2]), out[2] WORM_VM_TIMING, out[3] the words an
// entry takes (15; 13 before the settled and leafed stamps), then the ring's entries in slot order (seq 0: a slot never written), at most `capacity` words in
// all. Any block size; the host reads it while this validator's execution stream is idle. Not consensus.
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

// ---- Slice 3 (recovery): the bank carried across a term end and a checkpoint ----
// The committed bank's v2 section (worm_vm/coreb/carry.cuh: the carried manifest, the words, the blobs once per hash),
// at a term's end, the chain stopped (worm_vm_host.py export_section: the state export's last part, after the
// authority's). result[0] = the section's bytes (0: the bank was never opened, no section), result[1] = 1 once written
// into `out` (`capacity` bytes, at least result[0]), result[2] = 1 when an opened bank cannot be exported (a blob its
// registry names is not in this node's arena: no export to agree on). One thread: a term end, not the chain's path.
extern "C" __global__ void tc_live_sink_worm_vm_export(uint8_t* out, uint64_t capacity, uint64_t* result) {
  if (blockIdx.x || threadIdx.x) return;
  result[0] = result[1] = result[2] = 0;
  const auto& state = live_committed(validator);
  if (!state.worm_vm_open) return;
  const tc_worm::coreb::CarryWords words{state.worm_vm_units, state.worm_vm_mark_n, state.worm_vm_margin_bps};
  const tc_worm::coreb::Blobs blobs = auth::worm_vm_blobs();
  const uint64_t n = tc_worm::coreb::section_length(state.worm_vm, blobs, words, auth::worm_vm_carry_scratch);
  result[0] = n;
  if (!n || n > UINT32_MAX) { result[2] = 1; return; }
  if (!out || capacity < n) return;
  tc_worm::coreb::BufSink sink{out, 0, uint32_t(n), true};
  result[1] = tc_worm::coreb::put_section(sink, state.worm_vm, blobs, words, auth::worm_vm_carry_scratch) &&
              sink.fits && sink.len == n;
}

// Where a background checkpoint's snapshot (a copy of the committed state: core_b_live_sink/checkpoint.cuh) holds the
// bank and its words, the bank's fields and this module's blob arena (checkpoint_export.py VM_LAYOUT, in this order):
// the host lays the section out of the snapshot (checkpoint_export.vm_section) and reads the blobs its registry names
// from the arena with the copy engine at the take (worm_vm_host.py fetch_blobs: append-only, so a referenced byte never
// moves). Once, before the chain runs, as tc_live_sink_checkpoint_layout. Byte offsets: state-relative (words 3..7),
// bank-relative (9..58), record-relative after each record's size. Word 67: the worm guard table's digest in the state
// (TC_WORM_GUARD; 2^64 - 1 without), which the host's state root takes (it was the state's last 32 bytes before the bank).
// Version 2 (9 December, docs/worm.md): words 68..73, the owners' bridged AMBA (its count and
// entries, bank-relative; the entry's size and fields). A version-1 sink writes 68 words.
constexpr uint32_t WORM_VM_LAYOUT_WORDS = 74;
extern "C" __global__ void tc_live_sink_worm_vm_layout(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace tc_worm::coreb;
  const auto& s = live_committed(validator);
  const Bank& b = s.worm_vm;
  const WormRec& w = b.worms[0];
  const Owned& o = w.orders[0];
  const FundsEntry& f = b.funds[0];
  const AllocEntry& a = b.allocs[0];
  const AmbaEntry& x = b.amba[0];
  const auto rel = [](const void* base, const void* field) {
    return uint64_t(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(base));
  };
  out[0] = 0x313059414c4d5657ull;  // "WVMLAY01"
  out[1] = 2;
  out[2] = sizeof(s);
  out[3] = rel(&s, &s.worm_vm); out[4] = rel(&s, &s.worm_vm_units); out[5] = rel(&s, &s.worm_vm_mark_n);
  out[6] = rel(&s, &s.worm_vm_margin_bps); out[7] = rel(&s, &s.worm_vm_open);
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
#if TC_WORM_GUARD
  out[67] = rel(&s, s.worm.digest);
#else
  out[67] = UINT64_MAX;
#endif
  out[68] = rel(&b, &b.n_amba); out[69] = rel(&b, b.amba); out[70] = sizeof(x);
  out[71] = rel(&x, &x.owner); out[72] = rel(&x, &x.received); out[73] = rel(&x, &x.sent);
}
