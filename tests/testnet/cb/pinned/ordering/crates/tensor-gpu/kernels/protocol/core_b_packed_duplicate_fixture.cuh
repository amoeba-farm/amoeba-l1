// Single-owner RX. Remember only a generation already selected by ordinary frame_take.
__device__ bool packed_duplicate_bypass;
__device__ RangeArray<uint32_t> duplicate_slot;
__device__ RangeArray<uint64_t> duplicate_generation;
__device__ uint64_t duplicate_datagrams, duplicate_halves, duplicate_complete;

TC_FN uint32_t short_slot_limit() {
#if TC_CBC_LARGE_BODY
  return batch::WIRE_SLOTS_ - 1;
#else
  return batch::WIRE_SLOTS_;
#endif
}

TC_FN bool duplicate_identity(const batch::Entry& entry, uint32_t k) {
  return entry.source==0 && entry.total==state.sizes[k] && equal(entry.id,body_id(k),32);
}

TC_FN void remember_duplicate_route(uint32_t k) {
  if (lookup.slot>=short_slot_limit() || !lookup.generation || state.sizes[k]>batch::WIRE_BYTES) return;
  const auto& entry=batch::tc_wire[live.who][lookup.slot];
  if (entry.generation!=lookup.generation || (entry.state!=batch::W_PART && entry.state!=batch::W_DONE) ||
      !duplicate_identity(entry,k)) return;
  duplicate_slot[k]=lookup.slot;
  duplicate_generation[k]=lookup.generation;
}

TC_FN bool all_present(const batch::Entry& entry, uint32_t index, uint32_t halves) {
  if (!halves || halves>2 || (index&1) || uint64_t(index)+halves>transport::count(entry.total)) return false;
  const uint64_t mask=((uint64_t(1)<<halves)-1)<<(index%64);
  return (entry.present[index/64]&mask)==mask;
}

TC_FN bool skip_packed_duplicate(uint32_t k, uint32_t index, uint32_t halves) {
  const uint32_t limit=short_slot_limit();
  if (state.sizes[k]>batch::WIRE_BYTES || state.sizes[k]<batch::BODY_HEAD) return false;
  const auto* slots=batch::tc_wire[live.who];
  // The active W_PART route has priority in frame_take, including when only one half exists.
  if (lookup.slot<limit) {
    const auto& entry=slots[lookup.slot];
    if (entry.state==batch::W_PART && entry.generation==lookup.generation && duplicate_identity(entry,k)) {
      if (!all_present(entry,index,halves)) return false;
      ++duplicate_datagrams; duplicate_halves+=halves;
      batch::wstats(live.who).frames_dup+=halves;
      return true;
    }
  }
  const uint32_t slot=duplicate_slot[k];
  const uint64_t generation=duplicate_generation[k];
  if (!generation || slot>=limit) return false;
  const auto& entry=slots[slot];
  if (entry.state!=batch::W_DONE || entry.generation!=generation || entry.deferred ||
      !duplicate_identity(entry,k) || !all_present(entry,index,halves)) return false;
  // The ordinary scan takes the first matching slot. A different earlier partial must receive
  // any missing half; leave this uncommon case entirely to the canonical path.
  for (uint32_t i=0;i<slot;++i) {
    const auto& other=slots[i];
    if (other.state!=batch::W_FREE && !other.deferred && other.total==entry.total &&
        (other.source==0 || other.kind==batch::BODY_KEPT) && equal(other.id,entry.id,32)) return false;
  }
  ++duplicate_datagrams; ++duplicate_complete; duplicate_halves+=halves;
  batch::wstats(live.who).frames_dup+=halves;
  return true;
}
