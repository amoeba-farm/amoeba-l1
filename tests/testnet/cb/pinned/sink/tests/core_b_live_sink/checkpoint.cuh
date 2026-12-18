// Part of core_b_live_sink.cu, included only from there, in order (at file scope, under TC_CB_TERM_EAGER_EXEC).
// Holds: background checkpoints: namespace checkpoint, its kernels and checkpoint_turn.

// ---- Background checkpoints (docs/runtime.md) ----
// The host asks for one (a mapped word, `due`, set when its interval has passed and its last checkpoint is written);
// at the end of the next execution turn, a state generation boundary on this stream, the whole grid copies the
// committed state into the host's snapshot buffer (device memory; the same copy every job already makes of its
// bank) and records which range it ends at, then clears `due`. Nothing waits: the copy is one bank copy on the
// execution stream; a turn without `due` costs one load of it (by the grid's first thread) and one grid sync, which
// hands that thread's decision to the whole grid (every thread reading the host's word itself could see it change
// mid-turn and split the grid at the copy's syncs). Everything after the take is the host's: it copies the
// snapshot (and the opened keys) to host memory with the copy engine and lays the export out there
// (checkpoint_export.py). No kernel of the checkpoint path runs while the chain runs: on 1 December a single-thread
// readback kernel of the copy, beside the chain's cooperative grids, held them about 0.4 s a checkpoint. The layout
// (below) and the committed state's address are read once, at the start and at the term's end.
using CheckpointState = ExecTypes<Validator>::State;
namespace checkpoint {
#if TC_MARKET_TRANSFER
constexpr uint64_t CAPACITY=sizeof(CheckpointState)+xfer::MAX_BYTES;
#else
constexpr uint64_t CAPACITY=sizeof(CheckpointState);
#endif
__device__ CheckpointState* snapshot;
__device__ volatile uint64_t* mapped;  // host memory: [0] due (host 1, card 0 once taken), [1] rows, [2] position,
                                       // [3] takes, then the last executed range's Row (sizeof(Row) bytes)
__device__ unsigned long long taken, skipped;
__device__ uint32_t decided;
constexpr uint32_t ROW_AT = 4;         // words before the row
}
extern "C" __global__ void tc_live_sink_checkpoint_size(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) { out[0] = checkpoint::CAPACITY; out[1] = sizeof(Row); }
}
extern "C" __global__ void tc_live_sink_checkpoint_attach(CheckpointState* snapshot, uint64_t bytes, uint64_t* mapped,
                                                          uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = 0;
  if (checkpoint::snapshot || !snapshot || !mapped || bytes != checkpoint::CAPACITY ||
      (reinterpret_cast<uint64_t>(snapshot) & 15)) return;
  checkpoint::snapshot = snapshot;
  checkpoint::mapped = mapped;
  out[0] = 1;
}
// The layout the host needs to read a snapshot (checkpoint_export.py LAYOUT names these words in order, 47 of them),
// and the opened keys' table. Once, after the attach, before the chain runs.
extern "C" __global__ void tc_live_sink_checkpoint_layout(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
#if TC_RANGES
  for (unsigned i = 0; i < 103; ++i) out[i] = 0;
#elif TC_MARKET_TRANSFER
  for (unsigned i=0;i<85;++i) out[i]=0;
#elif TC_SPOT
  for (unsigned i = 0; i < spot_term::CHECKPOINT_WORDS; ++i) out[i] = 0;
#elif TC_UNIFIED
  for (unsigned i = 0; i < uni_term::CHECKPOINT_WORDS; ++i) out[i] = 0;
#else
  out[0]=0;
#endif
  const auto* s = checkpoint::snapshot;
  if (!s) return;
  const auto at = [&](const void* field) { return uint64_t(reinterpret_cast<const char*>(field) -
                                                           reinterpret_cast<const char*>(s)); };
  const auto& m = s->market;
  const auto& c = s->roots[0];
  const auto& v = s->sessions[0];
#if !TC_SPOT && !TC_UNIFIED
  const auto& o = m.orders[0];
#endif
  const auto* k = auth::opened_keys_pool;
  out[1] = sizeof(CheckpointState);
#if TC_UNIFIED
  // The unified engine (contract 14.6): words 2-17 and 40-45 all ones (no single market or state-level record), its
  // block at words 96-159 (core_b_unified.cuh checkpoint_layout): the driver's layout buffer must hold 160 words.
  for (unsigned i = 2; i < 18; ++i) out[i] = UINT64_MAX;
  uni_term::checkpoint_layout(m, s, out);
#elif TC_SPOT
  // A spot market's words 2-17 (its 48-byte row, no futures total) and its block at words 85-92 (core_b_spot.cuh
  // checkpoint_layout; checkpoint_export.SPOT_LAYOUT): the driver's layout buffer holds 96 words.
  spot_term::checkpoint_layout(m, s, out);
#else
  out[2] = at(&m.executed); out[3] = at(&m.live); out[4] = at(&m.levels[0][0]); out[5] = at(&m.orders[0]);
  out[6] = at(&m.accounts[0]);
#if TC_COLLATERAL
  out[7] = at(&m.total_collateral);
#else
  out[7] = UINT64_MAX;
#endif
  out[8] = TICKS; out[9] = ORDERS; out[10] = ACCOUNTS; out[11] = NIL;
  out[12] = uint64_t(reinterpret_cast<const char*>(&m.levels[0][1]) - reinterpret_cast<const char*>(&m.levels[0][0]));
  out[13] = uint64_t(reinterpret_cast<const char*>(&m.orders[1]) - reinterpret_cast<const char*>(&m.orders[0]));
  out[14] = uint64_t(reinterpret_cast<const char*>(&m.accounts[1]) - reinterpret_cast<const char*>(&m.accounts[0]));
  out[15] = uint64_t(reinterpret_cast<const char*>(&o.account) - reinterpret_cast<const char*>(&o));
  out[16] = uint64_t(reinterpret_cast<const char*>(&o.remaining) - reinterpret_cast<const char*>(&o));
  out[17] = uint64_t(reinterpret_cast<const char*>(&o.next) - reinterpret_cast<const char*>(&o));
#endif
  out[18] = at(&s->roots[0]); out[19] = uint64_t(reinterpret_cast<const char*>(&s->roots[1]) - reinterpret_cast<const char*>(&c));
  out[20] = runtime::ROOTS;
  out[21] = uint64_t(reinterpret_cast<const char*>(&c.exhausted) - reinterpret_cast<const char*>(&c));
  out[22] = uint64_t(reinterpret_cast<const char*>(&c.keyed) - reinterpret_cast<const char*>(&c));
  out[23] = uint64_t(reinterpret_cast<const char*>(&c.revoked) - reinterpret_cast<const char*>(&c));
  out[24] = uint64_t(reinterpret_cast<const char*>(&c.opened) - reinterpret_cast<const char*>(&c));
  out[25] = at(&s->sessions[0]); out[26] = uint64_t(reinterpret_cast<const char*>(&s->sessions[1]) - reinterpret_cast<const char*>(&v));
  out[27] = at(&s->session_count);
  out[28] = uint64_t(reinterpret_cast<const char*>(&v.active) - reinterpret_cast<const char*>(&v));
  out[29] = uint64_t(reinterpret_cast<const char*>(&v.id) - reinterpret_cast<const char*>(&v));
  out[30] = uint64_t(reinterpret_cast<const char*>(&v.granted_at) - reinterpret_cast<const char*>(&v));
  out[31] = uint64_t(reinterpret_cast<const char*>(v.key) - reinterpret_cast<const char*>(&v));
  out[32] = uint64_t(reinterpret_cast<const char*>(&v.nonce.top) - reinterpret_cast<const char*>(&v));
  out[33] = uint64_t(reinterpret_cast<const char*>(&v.nonce.used) - reinterpret_cast<const char*>(&v));
  out[34] = at(s->opened_root);
  out[35] = reinterpret_cast<uint64_t>(k);
  out[36] = uint64_t(reinterpret_cast<const char*>(k + 1) - reinterpret_cast<const char*>(k));
  out[37] = uint64_t(reinterpret_cast<const char*>(k->key) - reinterpret_cast<const char*>(k));
  out[38] = crypto::falcon::PUBLIC_BYTES;
  out[39] = auth::OPENED_POOL_CAP;
  // Version 2: the settlement record's fields (settle_words' order: phase, source, n, value, k, s; phase and source
  // one byte each, the rest u64), so a checkpoint keeps a Closed or Final market's record. No settlement: none.
#if TC_SETTLEMENT && !TC_UNIFIED
  const auto& r = s->settle.record;
  out[40] = at(&r.phase); out[41] = at(&r.source); out[42] = at(&r.n); out[43] = at(&r.value); out[44] = at(&r.k);
  out[45] = at(&r.s);
#if TC_RELIST
  if (live_committed(validator).settle.relist_week) {
    out[93] = relist::MARK; out[94] = at(&s->settle.relist_week); out[95] = at(&s->settle.terms);
  }
#endif
#else
  for (uint32_t i = 40; i < 46; ++i) out[i] = UINT64_MAX;
#endif
  // Version 3: where an opened key's entry holds its OPEN's position (OpenedKey.opened_at, 7 bytes), so the host
  // rebuilds the opened root in the order the OPENs applied.
  out[46] = uint64_t(reinterpret_cast<const char*>(k->opened_at) - reinterpret_cast<const char*>(k));
#if TC_CREDIT
  // Version 4 (a TC_CREDIT sink): the credit line's fields (credit_words' order: owner u32, then limit, D, R u64), so
  // the host lays out the export's credit words (format v5) and hashes them into the market's root.
  out[47] = at(&m.credit_owner); out[48] = at(&m.credit_limit); out[49] = at(&m.short_d); out[50] = at(&m.short_r);
  out[0] = 4;  // the layout's version
#else
  out[0] = 3;  // the layout's version
#endif
  // Falcon sessions (docs/keys-and-identity.md), whatever the version, after a marker
  // (checkpoint_export.FALCON_LAYOUT): where a session's scheme mark and way bytes are (Session.pad_align bytes 0 and 1),
  // and this sink's Falcon key table (auth.cuh falcon_keys[slots][ways]: entries of version u32, tag 32, key 897), which
  // the host reads with the copy engine for the Falcon sessions a snapshot names.
  const auto* f = auth::falcon_keys_pool;
  out[51] = 0x46414c434f4e5331ull;  // "FALCONS1"
  out[52] = uint64_t(reinterpret_cast<const char*>(&v.pad_align) - reinterpret_cast<const char*>(&v));
  out[53] = reinterpret_cast<uint64_t>(f);
  out[54] = sizeof(auth::FalconKey);
  out[55] = uint64_t(reinterpret_cast<const char*>(&f->version) - reinterpret_cast<const char*>(f));
  out[56] = uint64_t(reinterpret_cast<const char*>(f->tag) - reinterpret_cast<const char*>(f));
  out[57] = uint64_t(reinterpret_cast<const char*>(f->key) - reinterpret_cast<const char*>(f));
  out[58] = auth::FALCON_SLOTS; out[59] = auth::FALCON_WAYS;
  // Root pairs, backup contexts, root changes and deprecated schemes (docs/keys-and-identity.md),
  // after a marker (checkpoint_export.ROOT_PAIR_LAYOUT): where an opened key's
  // entry holds the SLH-DSA half an OPEN_PAIR gave (OpenedKey.slh); the backup contexts in the state (entries of
  // BACKUP_COMMITTED committed bytes, auth.cuh static_asserts), their count and the deprecated set after them (the last
  // field before the worm table); and this sink's changed-key table (auth.cuh changed_keys[slots][2], ChangedKey's
  // layout static_asserted), which the host reads for the changed slots a snapshot names. The marker also says
  // Cursor.opened's bits 1 and 2 are a ROOT_CHANGE's mark and way (auth.cuh changed_tag).
  out[60] = 0x524f4f5450415232ull;  // "ROOTPAR2"
  out[61] = uint64_t(reinterpret_cast<const char*>(k->slh) - reinterpret_cast<const char*>(k));
  out[62] = at(&s->backup[0]); out[63] = sizeof(auth::BackupContext); out[64] = auth::BACKUP_CONTEXTS;
  out[65] = auth::BACKUP_COMMITTED; out[66] = at(&s->backup_count); out[67] = at(&s->deprecated);
  out[68] = reinterpret_cast<uint64_t>(auth::changed_keys_pool); out[69] = sizeof(auth::ChangedKey);
  out[70] = auth::ROOT_CHANGE_SLOTS; out[71] = 2;
  out[75] = 0x4b4559504f4f4c31ull;  // KEYPOOL1. Entries carry their logical owner.
  out[76] = reinterpret_cast<uint64_t>(&auth::opened_key_count);
  out[77] = reinterpret_cast<uint64_t>(&auth::changed_key_count);
  out[78] = reinterpret_cast<uint64_t>(&auth::falcon_key_count);
  out[79] = uint64_t(auth::FALCON_POOL_CAP) << 32 | auth::CHANGED_POOL_CAP;
#if TC_ORACLE_CASH
  // The oracle's two totals (docs/oracle.md; oracle_words' order), after a marker
  // (checkpoint_export.ORACLE_LAYOUT): the host lays out the export's oracle words (format v6) and hashes them into the
  // market's root after the credit line. The driver's layout buffer holds 88 words.
  out[72] = 0x4f5241434c453031ull;  // "ORACLE01"
  out[73] = at(&m.oracle_in); out[74] = at(&m.oracle_out);
#endif
#if TC_MARKET_TRANSFER
  // The transfer section (checkpoint_export.TRANSFER_LAYOUT, words 80..84: after the key pools' KEYPOOL1 block, 75..79).
  // The driver's layout buffer holds 88 words (cb_live_term_gpu.Checkpointer.WORDS).
  out[80]=xfer::CHECKPOINT; out[81]=sizeof(CheckpointState);
  out[82]=xfer::size(xfer::section(live_committed(validator).market));
  out[83]=xfer::BASE; out[84]=xfer::count; out[1]=out[81]+out[82];
#endif
#if TC_RANGES
  out[96] = 0x52414e4745533031ull;  // RANGES01, follows WRELIST1 at 93..95
  out[97] = UINT64_MAX;  // distinguishes claim slots from the original field offsets
  out[98] = at(&m.rterms); out[99] = at(&m.pool_pay_at_0); out[100] = at(&m.pool_slope[0]);
  out[101] = at(&m.claims[0][0]); out[102] = at(&m.order_range[0]);
#endif
}
// The committed state's address (the term's end, the chain stopped): the host reads it with the copy engine and checks
// that its own export of it equals the card's (cb_live_term_gpu.Checkpointer.self_check).
extern "C" __global__ void tc_live_sink_checkpoint_committed(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = reinterpret_cast<uint64_t>(&live_committed(validator));
#if TC_MARKET_TRANSFER
  const auto* x=xfer::section(live_committed(validator).market);
  out[1]=reinterpret_cast<uint64_t>(x); out[2]=xfer::size(x);
#endif
}
extern "C" __global__ void tc_live_sink_checkpoint_stats(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) { out[0] = checkpoint::snapshot != nullptr; out[1] = checkpoint::taken; out[2] = checkpoint::skipped; }
}
TC_FN void checkpoint_turn(parallel::GridGroup g) {
  if (!checkpoint::snapshot) return;
  const CheckpointState* from = nullptr;
  if (!g.rank()) {
    checkpoint::decided = 0;
    if (checkpoint::mapped[0] == 1 && local.rows && !local.error) {
#if TC_CB_TEST_STATE_BANK && TC_CB_TERM_EAGER_EXEC
      // Running private rows ahead: the committed state is the public mark's bank (none yet: the next turn).
      const auto* pmark = local.private_mode ? public_mark() : nullptr;
      if (!local.private_mode || (pmark && pmark->bank < LIVE_STATE_BANKS)) checkpoint::decided = 1;
      else ++checkpoint::skipped;
#else
      checkpoint::decided = 1;
#endif
    }
  }
  g.sync();
  if (!checkpoint::decided) return;
#if TC_CB_TEST_STATE_BANK && TC_CB_TERM_EAGER_EXEC
  const auto* pmark = local.private_mode ? public_mark() : nullptr;
  from = pmark ? &live_bank(validator, pmark->bank) : &live_committed(validator);
#else
  from = &live_committed(validator);
#endif
#if TC_CB_TEST_STATE_BANK
  copy_live_bank(*from, *checkpoint::snapshot, g);
#else
  auth::copy_state(*from, *checkpoint::snapshot, g);
#endif
#if TC_MARKET_TRANSFER
  auto* dest=reinterpret_cast<uint64_t*>(checkpoint::snapshot+1);
  const auto* x=xfer::section(from->market);
  const unsigned length=xfer::size(x);
  for (unsigned i=g.rank();i<length/8;i+=g.size()) dest[i]=reinterpret_cast<const uint64_t*>(x)[i];
  if (!g.rank()) checkpoint::mapped[checkpoint::ROW_AT+sizeof(Row)/8]=length;
#endif
  g.sync();
  if (!g.rank()) {
    auto* m = const_cast<uint64_t*>(checkpoint::mapped);
    const auto* row = reinterpret_cast<const uint64_t*>(&local.results[local.rows - 1]);
    for (uint32_t i = 0; i < sizeof(Row) / 8; ++i) m[checkpoint::ROW_AT + i] = row[i];
    m[1] = local.rows; m[2] = local.applied.position; m[3] = ++checkpoint::taken;
    __threadfence_system();
    checkpoint::mapped[0] = 0;
  }
}
