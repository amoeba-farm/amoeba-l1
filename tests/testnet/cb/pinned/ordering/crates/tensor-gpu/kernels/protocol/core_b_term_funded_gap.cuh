// Included inside the isolated funded-stream fixture and its host scheduler test.
// Each ordinal in [floor, floor + slots) has a place in the native body store,
// including an ordinal whose first fragment has not arrived yet.
TC_FN bool gap_admits(uint32_t floor, uint32_t slots, uint32_t ordinal) {
  return ordinal >= floor && ordinal - floor < slots;
}

template<class State, class Entry>
TC_FN bool gap_reclaim(State& state, Entry* entries, uint32_t slots, uint32_t released) {
  while (state.gap_floor < released) {
    const uint32_t k = state.gap_floor;
    if (k >= state.next_archive || !state.durable_at[k] || !state.verified_at[k] || state.slot[k] >= slots)
      return false;
    auto& entry = entries[state.slot[k]];
    if (entry.generation != state.generation[k] || entry.state != batch::W_HELD) return false;
    if (entry.pins) break; // the execution listener can still own this exact generation
    entry.state = batch::W_FREE;
    ++state.gap_floor;
  }
  return true;
}

TC_FN uint64_t repair_word_mask(uint32_t frames, uint32_t word) {
  if (!frames || word > (frames-1)/64) return 0;
  const uint32_t remaining=frames-word*64;
  return remaining>=64 ? ~uint64_t(0) : (uint64_t(1)<<remaining)-1;
}

TC_FN bool first_missing_word(const uint64_t* present, uint32_t frames, uint32_t& word, uint64_t& missing) {
  for (word=0; word<(frames+63)/64; ++word) {
    missing=repair_word_mask(frames,word) & ~present[word];
    if (missing) return true;
  }
  return false;
}
