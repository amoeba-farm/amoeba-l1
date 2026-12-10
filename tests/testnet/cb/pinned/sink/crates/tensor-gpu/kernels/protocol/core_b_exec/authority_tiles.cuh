// Included by work.cuh inside tc::consensus::coreb for M1 authority.
template<uint32_t R, uint32_t S> struct AuthorityMessage {
  static constexpr uint32_t ROOT_WORDS = 0;
  uint8_t digest[32];
  uint32_t invalid, sealed;
  static constexpr unsigned ROOT_TILES = (auth::AuthKept<R,S>::ROOT_LEAVES + 63) / 64;
  static constexpr unsigned SESSION_TILES = (auth::AuthKept<R,S>::SESSION_LEAVES + 63) / 64;
  uint32_t dirty_exact, roots_dirty, sessions_dirty;
  uint32_t subgrid_total, subgrid_next, subgrid_done;
  uint16_t dirty_tiles[ROOT_TILES + SESSION_TILES];
};
// The ordinary single-run admission writes back exactly its walked chains.
// Publish the tile list at the caller's grid barrier, after both bitmaps are complete.
template<unsigned R, unsigned S, unsigned H, class Admit, class Group>
TC_FN void mark_authority_chains(auth::State<R,S,H>& child, const Admit& admit,
                                AuthorityMessage<R,S>& packet, Group g) {
  using Packet = AuthorityMessage<R,S>;
  if constexpr (Packet::ROOT_TILES > 0x8000 || Packet::SESSION_TILES > 0x8000) return;
  auto& kept = child.auth_kept;
  for (unsigned t = g.rank(); t < Packet::ROOT_TILES; t += g.size()) kept.roots.dirty[t] = 0;
  for (unsigned t = g.rank(); t < Packet::SESSION_TILES; t += g.size()) kept.sessions.dirty[t] = 0;
  g.sync();
  for (unsigned i = g.rank(); i < admit.active_chain_count; i += g.size()) {
    const unsigned ch = admit.active_chains[i];
    if (!admit.walked[ch]) continue;
    const unsigned leaf = (ch < S ? ch : ch - S) / auth::AUTH_GROUP;
    auto* bits = ch < S ? kept.sessions.dirty : kept.roots.dirty;
    atomicOr(reinterpret_cast<unsigned long long*>(bits + leaf / 64), 1ull << (leaf % 64));
  }
  g.sync();
  if (!g.rank()) {
    unsigned total = 0;
    for (unsigned t = 0; t < Packet::ROOT_TILES; ++t)
      if (kept.roots.dirty[t]) packet.dirty_tiles[total++] = uint16_t(t);
    packet.roots_dirty = total != 0;
    const unsigned roots = total;
    for (unsigned t = 0; t < Packet::SESSION_TILES; ++t)
      if (kept.sessions.dirty[t]) packet.dirty_tiles[total++] = uint16_t(0x8000u | t);
    packet.sessions_dirty = total != roots;
    packet.subgrid_total = total;
    packet.subgrid_next = packet.subgrid_done = 0;
    packet.dirty_exact = 1;
    if (!total) {
      auth::auth_m1_root<R>(child.session_count, kept.roots.nodes[1], kept.sessions.nodes[1], packet.digest);
      packet.sealed = 1;
    }
  }
}

// Only full idle CTAs enter. The completion counter hands off the tile roots
// to the last CTA. No block waits for another block to start or finish.
template<unsigned R, unsigned S, unsigned H>
static __device__ __noinline__ void finish_idle_authority(auth::State<R,S,H>& child, AuthorityMessage<R,S>& p, unsigned& claim) {
  if constexpr (auth::AuthKept<R,S>::ROOT_LEAVES >= 64 && auth::AuthKept<R,S>::SESSION_LEAVES >= 64) {
    for (;;) {
      if (!threadIdx.x) claim = atomicAdd(&p.subgrid_next, 1u);
      __syncthreads();
      const unsigned index = claim;
      if (index >= p.subgrid_total) return;
      const unsigned tile = p.dirty_tiles[index];
      auth::auth_fold_tile(child, tile & 0x8000u, tile & 0x7fffu, true);
      // fold_tile ends at a CTA barrier. Release all tile writes to the
      // completion counter and acquire the preceding completions before
      // handing the last-CTA decision to the rest of the block.
      if (!threadIdx.x) {
        __threadfence();
        claim = atomicAdd(&p.subgrid_done, 1u) + 1;
        __threadfence();
      }
      __syncthreads();
      const bool last = claim == p.subgrid_total;
      __syncthreads(); // all warps consumed claim before lane zero can reuse it
      if (last) {
        auto& kept = child.auth_kept;
        if (p.roots_dirty) merkle::fold_tile_roots(kept.roots, true);
        if (p.sessions_dirty) merkle::fold_tile_roots(kept.sessions, true);
        if (!threadIdx.x) {
          auth::auth_m1_root<R>(child.session_count, kept.roots.nodes[1], kept.sessions.nodes[1], p.digest);
          __threadfence();
          p.sealed = 1;
        }
        return;
      }
    }
  }
}
