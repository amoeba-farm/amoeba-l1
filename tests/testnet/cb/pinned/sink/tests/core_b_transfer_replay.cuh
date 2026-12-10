// A separate keyless sink context, with its own banks, key tables and receipt ring.
// Only a fresh module can select replay. No replay state can attach a signing board.
// The caller stages derived records until the whole ordered archive reaches the
// certified successor anchor and reproduces its signed opening digest.
namespace transfer_replay {
__device__ auth::Scratch scratch;
extern "C" __global__ void tc_live_sink_transfer_replay_mode(uint64_t* ok) {
  if (blockIdx.x || threadIdx.x) return;
  *ok=0;
  if (local.queue || local.rows) return;
  transfer_journal::replay_only=true; *ok=1;
}
extern "C" __global__ void tc_live_sink_transfer_replay_range(const uint8_t* body,uint64_t bytes,
    const uint8_t* node,transfer_journal::Record* records,uint32_t capacity,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0; out[1]=0;
  if (!transfer_journal::replay_only || opening_checked!=1 || local.rows || !node || !body || bytes<8 ||
      auth::read32(body)!=2) return;
  uint32_t count=auth::read32(body+4);
  if (!count || count>capacity || 8+8ull*count>bytes) return;
  local.error=OPENING_UNCHECKED;  // replay banks cannot publish live results
  auto& st=live_committed(validator);
  const auto& gen=actor_genesis(validator);
  st.ring_mode=settle::RING_RECORDED;
  for (unsigned i=0;i<count;++i) {
    uint64_t p=auth::read32(body+8+4ull*i);  // physical record order, as batch::verify_kept_leaves hashes it
    if (p<8+8ull*count || p+4>bytes) return;
    uint32_t length=auth::read32(body+p);
    if (p+4+length>bytes || length>auth::MAX_REQUEST_BYTES) return;
    auth::Result result{};
    auto admission=auth::apply(st,gen,body+p+4,length,result,scratch);
    if (admission==auth::CORRUPT_STATE) return;
    if (admission!=auth::APPLIED) continue;
    const auto* receipt=auth::receipt_at(st,result.position);
    if (!receipt) return;
    if (transfer_journal::applied(*receipt) &&
        !transfer_journal::materialize(xfer::section(st.market),*receipt,records[out[1]++])) return;
  }
  auth::set_version(st,node,0); out[0]=1;
}
// `group` (`size` bytes, null for none): the successor's registry when the replayed term's end upgraded it
// (activation::upgrade; docs/markets.md), so the digest is the upgraded opening's.
extern "C" __global__ void tc_live_sink_transfer_replay_end(uint64_t* pairs,uint32_t deprecated,uint8_t* digest,
                                                            const uint8_t* group,uint64_t size) {
  if (blockIdx.x || threadIdx.x) return;
  __builtin_memset(digest,0,32);
  if (!transfer_journal::replay_only || opening_checked!=1 || local.rows) return;
  const auto& st=live_committed(validator); const auto& gen=actor_genesis(validator);
  activation::Input input{group,size,nullptr,0};
  if (!term_end::opening_digest(st,gen,auth::signing_chain(gen.id),pairs,digest,deprecated,group ? &input : nullptr))
    __builtin_memset(digest,0,32);
}
}

// The recovery worker's high-water mark. Run on the execution stream, after a
// committed range, or on the idle sink at finish. Never select a preview bank.
extern "C" __global__ void tc_live_sink_transfer_cut(uint64_t* pairs,uint32_t capacity,uint8_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  auth::write64(out,0);
  if (transfer_journal::replay_only || local.error || opening_checked!=1 || capacity!=xfer::count) return;
  const auto* mark=local.private_mode ? public_mark() : nullptr;
  if (local.private_mode && (!mark || mark->bank>=LIVE_STATE_BANKS)) return;
  const auto& st=mark ? live_bank(validator,mark->bank) : live_committed(validator);
  const auto& gen=actor_genesis(validator);
  uint64_t ordered=0;
  if (local.rows) {
    const auto& row=local.results[local.rows-1];
    if (row.executed!=st.market.executed) return;
    ordered=row.ordered; __builtin_memcpy(out+32,row.node,32);
  } else __builtin_memcpy(out+32,gen.id,32);
  if (!term_end::opening_digest(st,gen,auth::signing_chain(gen.id),pairs,out+64,st.deprecated)) return;
  auth::write64(out+8,ordered); auth::write64(out+16,st.market.executed); auth::write64(out+24,st.deprecated);
  for (unsigned i=0;i<xfer::count;++i) {
    auto* l=xfer::lane(xfer::section(st.market),i); auto* d=out+96+56ull*i;
    __builtin_memcpy(d,l+40,8); __builtin_memcpy(d+8,l+56,16); __builtin_memcpy(d+24,l+88,32);
  }
  auth::write64(out,1);
}
