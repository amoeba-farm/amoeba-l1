// Part of admit.cuh, included only from there (inside namespace tc::parallel::wadmit; under #if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR).
// Stage C's scan of the admitted requests (their positions), the parallel opening (TC_CB_TEST_PARALLEL_OPENING),
// the window's admission (window), its records, the copies, and the diagnostics line (TC_WALK_DIAG).

TC_FN uint32_t admission_warp_sum(uint32_t value, uint32_t lane, unsigned mask) {
  for (uint32_t step = 1; step < 32; step <<= 1) {
    const uint32_t earlier = __shfl_up_sync(mask, value, step);
    if (lane >= step) value += earlier;
  }
  return value;
}

// An exclusive scan of the apply bits gives canonical admission positions.
// The same scan checks each retry against the earliest position at which its
// saved ring slot could have been overwritten.
template<bool CountNonceEvents, uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void scan_admitted(Work<R,S,H>* a, uint32_t begin, uint32_t end,
                                                 uint64_t base, bool direct) {
  if (blockIdx.x) return;
  const uint32_t t = threadIdx.x, lanes = blockDim.x;
#if TC_CB_SPARSE_ADMISSION
  __shared__ uint32_t warp_totals[32];
  const uint32_t warp = t / 32, lane = t % 32, warps = (lanes + 31) / 32;
  const uint32_t width = min(32u, lanes - 32 * warp);
  const unsigned mask = 0xffffffffu >> (32 - width);
#else
  __shared__ uint32_t totals[1024];
#endif
  const uint32_t chunk = (end - begin + lanes - 1) / lanes;
  const uint32_t lo = min(end, begin + t * chunk), hi = min(end, lo + chunk);
  auto applies = [&](uint32_t i) {
#ifdef TC_ADMIT_BREAK_REFUSED_COUNTS
    if (!direct) return a->key[i] < Work<R,S,H>::CHAINS;
#endif
    return a->adm[i] == auth::APPLIED;
  };
  uint32_t local = 0;
  for (uint32_t i = lo; i < hi; ++i) local += applies(i);
#if TC_CB_SPARSE_ADMISSION
  const uint32_t within = admission_warp_sum(local, lane, mask);
  if (lane + 1 == width) warp_totals[warp] = within;
  __syncthreads();
  if (!warp) {
    const uint32_t subtotal = lane < warps ? warp_totals[lane] : 0;
    const uint32_t prefix = admission_warp_sum(subtotal, lane, mask);
    if (lane < warps) warp_totals[lane] = prefix;
  }
  __syncthreads();
  uint32_t k = within - local + (warp ? warp_totals[warp - 1] : 0);
  const uint32_t count = warp_totals[warps - 1];
#else
  totals[t] = local;
  __syncthreads();
  for (uint32_t stride = 1; stride < lanes; stride <<= 1) {
    const uint32_t earlier = t >= stride ? totals[t - stride] : 0;
    __syncthreads();
    totals[t] += earlier;
    __syncthreads();
  }
  uint32_t k = totals[t] - local;
  const uint32_t count = totals[lanes - 1];
#endif
  bool wrong = false;
  for (uint32_t i = lo; i < hi; ++i) {
    a->k[i] = k;
    if (!direct && a->assume[i]) {
      const bool there = slot_reused_at<H>(base, a->ring[i] - 1) > base + k;
      wrong |= there != (a->assume[i] == 1);
    }
    k += applies(i);
  }
#ifdef TC_ADMIT_BREAK_NO_INVALIDATE
  wrong = false;
#endif
  if (wrong) atomicOr(&a->fallback, FB_ASSUMED);
  if (!t) {
    a->applied = count;
#if TC_CB_NONCE_PREFIX
    if (CountNonceEvents && direct) nonce_fast_events += a->applied;
#endif
  }
}

#if TC_CB_TEST_PARALLEL_OPENING && TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
// The opening tape may contain contiguous grant runs for independent accounts.
// Every request keeps its tape position and installs the session at that index.
template<uint32_t R, uint32_t S, uint32_t H, typename Out, typename W>
static __device__ __noinline__ bool opening_grant_window(auth::State<R,S,H>* s,
    const auth::Genesis<R>* genesis, const auth::Request* requests, uint32_t begin, uint32_t end,
    Out outputs, W* w, const VerificationFact* facts, auth::Scratch* scratch, GridGroup grid,
    ReceiptLease* lease) {
  auto& a = w->admit;
  const uint32_t rank = grid.rank(), lanes = grid.size(), count = end - begin;
  if (!count || count > S || count > H || s->session_count || s->market.executed ||
      s->receipt_count || !auth::consistent(*s) || s->deprecated) return false;   // (deprecated: apply_with decides)
#if TC_LIST_STREAM && !TC_UNIFIED
  if (s->market.market == settle::LIST_STREAM) return false;
#endif
#if TC_SETTLEMENT && !TC_UNIFIED
  if (s->settle.record.phase != settle::PHASE_OPEN) return false;
#endif
  if (!rank) a.mixed_bad = 0;
  for (uint32_t account = rank; account < R; account += lanes) a.walked[account] = 0;
  grid.sync();
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const auto& rq = requests[i];
    auth::Parsed p;
#if TC_UNIFIED
    if (!auth::parse(rq.bytes, rq.length, p) || p.kind != auth::GRANT || p.account >= R ||
        !auth::equal(rq.bytes + 32, auth::signing_chain(genesis->id), 32) ||
#else
    if (!auth::parse(rq.bytes, rq.length, p) || p.kind != auth::GRANT || p.account >= R ||
        p.market != s->market.market || !auth::equal(rq.bytes + 32, auth::signing_chain(genesis->id), 32) ||
#endif
        !auth::root_keyed(*s, p.account) || !auth::root_key(*s, *genesis, p.account) ||
        auth::root_slh(*s, *genesis, p.account) ||   // a paired root's grant opens a backup context (apply_with)
        auth::r_committed(rq.bytes) ||                // and a Falcon-only root's with an R commitment is MALFORMED
        s->deprecated ||                              // a market with a deprecated scheme: apply_with decides
        !fact_verify(facts[i], true, auth::root_key(*s, *genesis, p.account), &rq, p, scratch[i])) {
      atomicOr(&a.mixed_bad, 1u);
      continue;
    }
    a.account[i] = p.account;
    a.nonce[i] = p.nonce;
  }
  grid.sync();
  const bool parsed_bad = a.mixed_bad != 0;
  grid.sync();
  if (parsed_bad) return false;
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t account = a.account[i];
    const auto& opening = s->roots[account];
    const uint64_t nonce = a.nonce[i];
    const bool head = i == begin || account != a.account[i - 1];
    // The per-account session cap (auth::session_caps_reached): an account's grants run end to end here (walked), so
    // one with SESSION_ACCOUNT_CAP before it in its run is past the cap: apply_with decides the window.
    if ((i - begin >= auth::SESSION_ACCOUNT_CAP && a.account[i - auth::SESSION_ACCOUNT_CAP] == account) ||
        nonce < opening.revoked ||
        (head && (opening.exhausted || nonce != opening.next || atomicOr(&a.walked[account], 1u))) ||
        (!head && (a.nonce[i - 1] == UINT64_MAX || nonce != a.nonce[i - 1] + 1))) {
      atomicOr(&a.mixed_bad, 1u);
    }
  }
  grid.sync();
  const bool nonce_bad = a.mixed_bad != 0;
  grid.sync();
  if (nonce_bad || (lease && !can_cover<H>(*lease, 0, count))) return false;
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    auto& session = s->sessions[i - begin];
    auto& work = scratch[i];
    const auto* key = requests[i].bytes + auth::HEADER_BYTES;
    // Keep an unfinished table invalid for the candidate bank's table reuse.
    session.granted_at = 0;
#if TC_CB_LAZY_KEY_TABLES
    const bool key_valid = (facts[i].grant_table && crypto::ed25519::fast::matches(key, 32, *facts[i].grant_table))
        ? crypto::ed25519::canonical_key_point(key, work.prepare_work.row, work.ed)
        : crypto::ed25519::public_key_point(key, work.prepare_work.row, work.ed);
    if (!key_valid) {
      atomicOr(&a.mixed_bad, 1u);
    } else {
      auth::lazy_install_point(i - begin, key, work.prepare_work.row);
    }
#else
    if (!crypto::ed25519::public_key_point(key, work.prepare_work.row, work.ed) ||
        !crypto::ed25519::fast::prepare_point<auth::SESSION_TABLE>(
            key, session.table, work.prepare_z, work.prepare_work)) {
      atomicOr(&a.mixed_bad, 1u);
    }
#endif
  }
  grid.sync();
  if (a.mixed_bad) return false;
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t slot = i - begin;
    const uint64_t position = uint64_t(slot) + 1;
    const uint32_t account = a.account[i];
    const uint64_t nonce = a.nonce[i];
    auto& session = s->sessions[slot];
    session.account = account;
    session.active = 1;
    session.id = nonce;
    session.granted_at = position;
    session.nonce = {};
    session.pad_align = 0;   // an Ed25519 session (only GRANTs open here; auth.cuh session_mark)
#if TC_CB_LAZY_KEY_TABLES
    const auto* key = requests[i].bytes + auth::HEADER_BYTES;
    for (uint32_t b = 0; b < 32; ++b) session.key[b] = key[b];
#else
    for (uint32_t b = 0; b < 32; ++b) session.key[b] = session.table.key[b];
#endif
    if (i + 1 == end || account != a.account[i + 1]) {
      auto& cursor = s->roots[account];
      cursor.next = nonce;
      auth::consume(cursor);
    }
    auto&& out = outputs[i];
    out.admission = auth::APPLIED;
    out.result = {};
    out.result.position = position;
    out.result.kind = auth::GRANT;
    out.result.trade.position = position;
    auto& receipt = s->receipts[slot];
    receipt = {};
    receipt.account = account;
    receipt.root = 1;
    receipt.nonce = nonce;
    request_id(requests[i].bytes, auth::HEADER_BYTES + auth::body_size(auth::GRANT), receipt.request);
    if (!auth::control_leaf(out.result, receipt.request)) out.admission = auth::CORRUPT_STATE;
    for (uint32_t b = 0; b < 32; ++b) {
      out.result.history[b] = out.result.trade.digest[b];
    }
    finish_output(outputs, i);
    receipt.result = out.result;
  }
  grid.sync();
  if (!rank) {
#if TC_SETTLEMENT && TC_FORMAT_B
    auth::settle_rebase(*s);
#endif
    s->market.executed = count;
    s->receipt_count = count;
    s->session_count = count;
    for (uint32_t b = 0; b < 32; ++b) s->history[b] = outputs[end - 1].result.history[b];
    w->applications += count;
    ++a.runs;
    ++a.par_runs;
    a.par_events += count;
    atomicAdd(&stats[0], 1ull);
    atomicAdd(&stats[1], 1ull);
    atomicAdd(&stats[2], static_cast<unsigned long long>(count));
  }
  grid.sync();
  if (lease && lease->parent) lease->covered += count;
  return true;
}
#endif

// The window's requests [begin, end) admitted on `s` (the state the in-order loop admits on), with
// the deferred trades in `w` (w->trade_count etc.), as `for i: apply_with(...)` would leave them.
// Deferred: execute_prefixes' bookkeeping (error, event_positions, event_trades); otherwise
// walk_slots_window's (hash). Every thread of the grid calls it.
template<bool Deferred,uint32_t R,uint32_t S,uint32_t H,typename Out,typename W>
static __device__ __noinline__ void window(auth::State<R,S,H>* s, const auth::Genesis<R>* genesis, const auth::Request* requests,
    uint32_t begin, uint32_t end, Out outputs, W* w, const VerificationFact* facts, auth::Scratch* scratch, GridGroup grid,
    ReceiptLease* lease, uint32_t prepared_slots, bool cached_falcon_parses) {
  using A = Work<R,S,H>;
  A* a = &w->admit;
#if TC_AUTH_MERKLE_AUTHORITY
  if (!grid.rank()) a->admit_exact = 0;
#endif
#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
  unsigned long long t_ = 0;
  if (!grid.rank()) t_ = diag_now();
#endif
#if TC_CB_TEST_PARALLEL_OPENING && TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
  if constexpr (!Deferred && A::GRANT_TABLES < S) {
    if (certified_nonce_prefix && end - begin > (TC_CB_LAZY_KEY_TABLES ? 32u : A::GRANT_TABLES) &&
        opening_grant_window(s, genesis, requests, begin, end, outputs, w, facts, scratch, grid, lease)) return;
    if (lease && lease->failed) return;
  }
#endif
  uint32_t b = begin;
  // Controls can replace a key or revoke it. Locate them once from immutable
  // request headers, then authenticate each trade only in its own run.
  if (!grid.rank()) {
    a->barrier = end;
    a->fallback = a->static_refused = 0;
    a->grant_count = 0;
#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
    a->mixed_grants = 0;
#endif
  }
  grid.sync();
  for (uint32_t i = begin + grid.rank(); i < end; i += grid.size()) {
#if TC_UNIFIED
    a->control_at[i] = control_boundary(requests[i], *genesis, s->chain);
#else
    a->control_at[i] = control_boundary(requests[i], *genesis, s->market.market);
#endif
    a->prepared_grant[i] = A::GRANT_TABLES;
#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
    if (a->control_at[i]) {
      const uint32_t at = atomicAdd(&a->mixed_grants, 1u);
      a->sorted_grants[at] = i;
    }
#endif
    if (!a->control_at[i] || facts[i].profile != 1 || !facts[i].valid || facts[i].grant_table) continue;
    auth::Parsed p;
    if (!auth::parse(requests[i].bytes, requests[i].length, p) || !auth::grant_kind(p.kind) ||
        (p.kind == auth::GRANT_KEYED && p.body[0] != auth::SCHEME_ED25519)) continue;
    const uint8_t* granted = grant_payload(requests[i]);
    const uint32_t slot = atomicAdd(&a->grant_count, 1u);
    if (slot >= A::GRANT_TABLES) continue;
    // This table is derived only from the verified public key. Slot choice,
    // root nonce, signature binding and rejection stay in ordered admission.
    auto& work = scratch[i];
#if TC_CB_LAZY_KEY_TABLES
    if (crypto::ed25519::public_key_point(granted, a->grant_points[slot], work.ed)) {
      for (uint32_t b = 0; b < 32; ++b) a->grant_keys[slot][b] = granted[b];
      a->prepared_grant[i] = slot;
    }
#else
    if (crypto::ed25519::public_key_point(granted, work.prepare_work.row, work.ed) &&
        crypto::ed25519::fast::prepare_point<auth::SESSION_TABLE>(
            granted, a->grant_tables[slot], work.prepare_z, work.prepare_work))
      a->prepared_grant[i] = slot;
#endif
  }
  grid.sync();
  a->sessions.build(*s, grid);
#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
  if constexpr (!Deferred) {
    if (certified_nonce_prefix && blockDim.x >= 32 && !(blockDim.x % 32) &&
        mixed_grant_window(s, genesis, requests, begin, end, outputs, w, facts, scratch, grid, lease, cached_falcon_parses)) return;
    if (lease && lease->failed) return;
  }
#endif
#ifdef TC_ADMIT_BREAK_STALE
  bool fresh = true;  // Broken build (X5): A made once a window, not again after a barrier.
#endif
  while (b < end) {
    // A, up to the next control, against the state as it is now.
    const uint32_t rc0 = *reinterpret_cast<volatile uint32_t*>(&s->receipt_count);
#if TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
    const bool probe_nonce=certified_nonce_prefix && blockDim.x>=32 && !(blockDim.x%32);
#else
    constexpr bool probe_nonce=false;
#endif
#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
    const bool controls = a->mixed_grants != 0;
#else
    constexpr bool controls = true;
#endif
    if (!probe_nonce)
      for (uint32_t j = grid.rank(); j < 2 * H; j += grid.size()) a->table[j] = 0;
    if (b != begin && !grid.rank()) {
      a->barrier = end;
      if (!controls) a->fallback = a->static_refused = 0;
    }
    if (!probe_nonce || b != begin || controls) grid.sync();
    if (!probe_nonce) {
      if (!materialize<H>(lease,s->receipts,grid,true)) return;
      ring_build(s, a, rc0 < H ? rc0 : H, grid);
      grid.sync();
    }
    uint32_t trade_end = end;
    if (controls) {
      // The join above retires every reader of a failed mixed-window verdict.
      // Publish the fresh run flags at the control scan's existing join.
      if (!grid.rank()) a->fallback = a->static_refused = 0;
      for (uint32_t i = b + grid.rank(); i < end; i += grid.size()) {
#if TC_CB_REFUSED_CONTROLS
        if (a->control_at[i] && !refused_control(s, genesis, &requests[i], &facts[i], &scratch[i], &a->control_at[i]))
#else
        if (a->control_at[i])
#endif
          atomicMin(&a->barrier, i);
      }
      grid.sync();
      trade_end = *reinterpret_cast<volatile uint32_t*>(&a->barrier);
    }
    TC_ADMIT_SPAN(0);
#ifdef TC_ADMIT_BREAK_STALE
    if (fresh)
#endif
    for (uint32_t i = b + grid.task_rank(); i < trade_end; i += grid.size()) {
      admit_static(s, genesis, &requests[i], &facts[i], &scratch[i], a, i, !probe_nonce);
      if (a->key[i] == BARRIER) atomicMin(&a->barrier, i);
    }
#ifdef TC_ADMIT_BREAK_STALE
    else for (uint32_t i = b + grid.task_rank(); i < trade_end; i += grid.size()) { a->assume[i] = 0; if (a->key[i] == BARRIER) atomicMin(&a->barrier, i); }
    fresh = false;
#endif
    grid.sync();
    TC_ADMIT_SPAN(1);
    const uint32_t x = *reinterpret_cast<volatile uint32_t*>(&a->barrier);
    const uint64_t base = *reinterpret_cast<volatile uint64_t*>(&s->market.executed);
    const uint32_t tc0 = *reinterpret_cast<volatile uint32_t*>(&w->trade_count);
    bool serial = false;
    if (x > b) {
      // Runs the parallel form does not decide: all of it in order instead.
#if TC_MAKER_SLOTS
      const uint64_t last = slots::POSITION_LAST;
#else
      const uint64_t last = UINT64_MAX;
#endif
      uint32_t state = !auth::consistent(*s) || x - b > H || base >= last || uint64_t(x - b) >= last - base;
#if TC_SETTLEMENT && !TC_UNIFIED
      uint32_t closed = s->settle.record.phase != settle::PHASE_OPEN;
#else
      uint32_t closed = 0;
#endif
      if (state || closed) {
        serial = true;
        if (!grid.rank()) { a->fb_state += state; a->fb_closed += !state && closed; atomicAdd(&stats[5 + (state ? 3 : 2)], 1ull); }
      }
    }
    if (x > b && !serial) {
      // A failed consecutive proof uses nonce_highest for its tile counts.
      const bool bitmap_ready = probe_nonce && !prepared_slots;
      compact_active_chains(s, a, b, x, grid, bitmap_ready ? s->session_count : 0);
      bool direct=false;
      bool consecutive=false;
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
      bool partial_nonces = false;
#endif
#if TC_CB_NONCE_PREFIX
      if (probe_nonce) {
        consecutive = prepared_slots && try_consecutive_nonces(s, a, b, x, prepared_slots, grid);
        direct = consecutive || try_nonce_bitmap(s, a, b, x, s->session_count, grid, bitmap_ready) ||
                 ((!TC_CB_SPARSE_ADMISSION || !((a->nonce_phase1_bad | a->nonce_bitmap_bad) & NONCE_NOT_ALL_APPLIED)) &&
                  try_nonce_prefix(s, a, b, x, s->session_count, grid));
        if (!direct) {
          bool projected = false;
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_S5C_RECEIPT_SKIP
          projected = project_opening_receipts(s, a, b, x, base, min(rc0, H), grid, lease);
          if (lease && lease->failed) return;
          if (projected) {
            // Also mark intra-window duplicate (session, nonce) chains so
            // try_nonce_bitmap<true> decides all non-conflicting sessions in
            // parallel even when a range contains revokes and nonce conflicts.
            for (uint32_t slot = grid.rank(); slot < 2 * H; slot += grid.size()) a->table[slot] = 0;
            grid.sync();
            for (uint32_t i = b + grid.rank(); i < x; i += grid.size()) {
              const uint32_t key = a->key[i];
              if (key >= s->session_count) continue;
              const uint64_t nonce = a->nonce[i];
              uint32_t slot = ring_hash(key, 0, 0, nonce) & (2 * H - 1);
              while (true) {
                const uint32_t event = atomicCAS(&a->table[slot], 0u, i + 1);
                if (!event) break;
                if (a->key[event - 1] == key && a->nonce[event - 1] == nonce) {
                  if (!atomicExch(&a->ordered_chain[key], 1u)) atomicAdd(&a->ordered_count, 1u);
                  break;
                }
                slot = (slot + 1) & (2 * H - 1);
              }
            }
            grid.sync();
          }
          partial_nonces = projected && a->ordered_count &&
              (try_nonce_bitmap<true>(s, a, b, x, s->session_count, grid) ||
               try_nonce_prefix<true>(s, a, b, x, s->session_count, grid));
#endif
          if (!projected) {
            for (uint32_t j=grid.rank();j<2*H;j+=grid.size()) a->table[j]=0;
            grid.sync();
            if (!materialize<H>(lease,s->receipts,grid,true)) return;
            ring_build(s,a,rc0 < H ? rc0 : H,grid);
            grid.sync();
            for (uint32_t i=b+grid.rank();i<x;i+=grid.size())
              if (a->key[i]<A::CHAINS)
                a->ring[i]=ring_find(s,a,a->account[i],(a->flags[i]>>1)&1u,a->session[i],a->nonce[i]);
            grid.sync();
          }
        }
      }
#endif
      if (!direct) {
        // B: one warp a chain. The immutable admission keys identify the
        // smallest active span for each cursor, including the retry path.
        const uint32_t nactive = a->active_chain_count;
        for (uint32_t idx = grid.rank(); idx < nactive; idx += grid.size()) {
          const uint32_t c = a->active_chains[idx];
          a->chain_first[c] = x;
          a->chain_end[c] = b;
        }
        grid.sync();
        for (uint32_t i = b + grid.rank(); i < x; i += grid.size()) {
          const uint32_t c = a->key[i];
          if (c < A::CHAINS) {
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
            if (partial_nonces && !a->ordered_chain[c]) continue;
#endif
            atomicMin(&a->chain_first[c], i);
            atomicMax(&a->chain_end[c], i + 1);
          }
        }
        grid.sync();
        const uint32_t warp = grid.rank() / 32, warps = grid.size() / 32;
        for (uint32_t idx = warp; idx < nactive; idx += warps) {
          const uint32_t c = a->active_chains[idx];
          const uint32_t first = a->chain_first[c], end = a->chain_end[c];
          if (first < end) chain(s, a, c, b, first, end, base, lease);
        }
        grid.sync();
      }
      TC_ADMIT_SPAN(2);
      // A successful full nonce proof applies every chain row. The other
      // rows before x are exactly the static refusals.
      const bool all_applied = consecutive || (direct && !a->static_refused);
      if (!all_applied) {
        scan_admitted(a, b, x, base, direct);
        grid.sync();
      } else if (!consecutive && !grid.rank()) {
        a->applied = x - b;
#if TC_CB_NONCE_PREFIX
        nonce_fast_events += x - b;
#endif
      }
#if TC_CB_REFINE_RECEIPT_VISIBILITY
      if (!direct) refine_receipt_visibility(s, a, b, x, A::CHAINS, base, grid, lease);
#endif
      TC_ADMIT_SPAN(3);
      const uint32_t fb = *reinterpret_cast<volatile uint32_t*>(&a->fallback);
      if (fb) {
        serial = true;
        if (!grid.rank()) {
          if (fb & FB_ASSUMED) { ++a->fb_assumed; atomicAdd(&stats[5], 1ull); }
          else { ++a->fb_two; atomicAdd(&stats[6], 1ull); }
        }
      } else {
        const uint32_t K = all_applied ? x - b : *reinterpret_cast<volatile uint32_t*>(&a->applied);
        if (lease && !can_cover<H>(*lease,base,K)) return;
        // C1: retries read the ring before anything here writes it.
        if (!direct) {
          for (uint32_t i = b + grid.rank(); i < x; i += grid.size()) {
            if (a->adm[i] != auth::RETRY) continue;
            const uint32_t m = a->match[i];
            if (m & FROM_RING) outputs[i].result = opening_receipt<H>(s->receipts, m & ~FROM_RING, lease).result;
            else {
              const uint32_t j = m - 1;
              auth::Result r = {}; r.position = base + a->k[j] + 1; r.kind = a->kind[j]; r.trade.position = r.position;
              outputs[i].result = r;
            }
          }
          grid.sync();
        }
        // C2: results, deferred trades and receipts at their positions.
        for (uint32_t i = b + grid.rank(); i < x; i += grid.size()) {
          auto&& out = outputs[i];
          const uint32_t adm = a->adm[i], k = all_applied ? i - b : a->k[i];
          out.admission = auth::Admission(adm);
          if (adm == auth::APPLIED) {
            const uint64_t position = base + k + 1;
            const uint32_t t = tc0 + k;
            const bool root = a->flags[i] & 2;
            auth::Result r = {}; r.position = position; r.kind = a->kind[i]; r.trade.position = position;
            out.result = r;
            w->trades[t] = a->trade[i]; w->positions[t] = position;
            for (unsigned q = 0; q < 32; ++q) w->requests[t][q] = a->id[i][q];
            w->trade_to_event[t] = i;
            auto& saved = s->receipts[(position - 1) % H];
            saved = {}; saved.account = a->account[i]; saved.root = root; saved.nonce = a->nonce[i];
            // A root receipt's session word: a CASH request's op (auth.cuh root_receipt_word).
#if TC_SPOT || TC_UNIFIED
            saved.session = root ? auth::root_receipt_word(a->kind[i], a->trade[i].op, a->trade[i].side) : a->session[i];
#else
            saved.session = root ? auth::root_receipt_word(a->kind[i], a->trade[i].op) : a->session[i];
#endif
#if TC_COLLATERAL
            if (a->kind[i] == auth::CASH) saved.cash_op = a->trade[i].op;   // a transfer's fact (core_b_bridge_sink.cuh)
#endif
            for (unsigned q = 0; q < 32; ++q) saved.request[q] = a->id[i][q];
            saved.result = r;
          } else if (adm != auth::RETRY) out.result = auth::Result{};
          const uint32_t took = adm == auth::APPLIED;
          if constexpr (Deferred) { out.error = 0; w->event_positions[i] = base + k + took; w->event_trades[i] = tc0 + k + took; }
          else finish_output(outputs, i);
        }
        const uint32_t nactive_wb = a->active_chain_count;
        for (uint32_t idx = grid.rank(); idx < nactive_wb; idx += grid.size()) {
          const uint32_t c = a->active_chains[idx];
          if (!a->walked[c]) continue;
          if (c < S) {
            s->sessions[c].nonce.top = a->top[c];
            s->sessions[c].nonce.used = a->used[c];
          } else {
            s->roots[c - S].next = a->top[c];
            s->roots[c - S].exhausted = uint32_t(a->used[c]);
          }
        }
        if (!grid.rank()) {
#if TC_SETTLEMENT && TC_FORMAT_B
          auth::settle_rebase(*s);  // what each request's apply_with does first (once is the same)
#endif
#if TC_AUTH_MERKLE_AUTHORITY
          a->admit_exact = b == begin && x == end;
#endif
          s->market.executed = base + K;
          s->receipt_count = rc0 + K < H ? rc0 + K : H;
          if (K) for (unsigned q = 0; q < 32; ++q) s->history[q] = 0;  // the last applied's leaf: a deferred trade's, zero
          w->trade_count = tc0 + K; w->applications += x - b;
          ++a->par_runs; a->par_events += x - b; atomicAdd(&stats[1], 1ull); atomicAdd(&stats[2], (unsigned long long)(x - b));
        }
        grid.sync();
        if (lease && lease->parent) lease->covered+=K;
        TC_ADMIT_SPAN(4);
      }
    }
    if ((serial || x<end) && !materialize<H>(lease,s->receipts,grid,true)) return;
    if (!grid.rank()) {
      if (x > b) { ++a->runs; atomicAdd(&stats[0], 1ull); }
      if (serial) { for (uint32_t i = b; i < x; ++i) serial_one<Deferred>(s, genesis, requests, i, outputs, w, facts, scratch);
                    a->serial_events += x - b; atomicAdd(&stats[3], (unsigned long long)(x - b)); }
      if (x < end) {
        a->grant_destination = S;
        serial_one<Deferred>(s, genesis, requests, x, outputs, w, facts, scratch, true);
        ++a->barriers; atomicAdd(&stats[4], 1ull);
      }
    }
    grid.sync();
#if !TC_CB_LAZY_KEY_TABLES
    if (x < end && a->grant_destination < S) {
      // The ordered control chose the slot and bound its exact key. Other
      // requests cannot use it until the complete table is in the candidate.
      auto* to = reinterpret_cast<uint32_t*>(&s->sessions[a->grant_destination].table);
      const auto* from = reinterpret_cast<const uint32_t*>(a->grant_source);
      for (uint32_t i = grid.rank(); i < sizeof(auth::SessionTable) / sizeof(uint32_t); i += grid.size())
        to[i] = from[i];
      grid.sync();
    }
#endif
    if (x < end && a->grant_changed) a->sessions.build(*s, grid);
    TC_ADMIT_SPAN(5);
    b = x + 1;
  }
}
#undef TC_ADMIT_SPAN

// The private full-range candidate has armed every root signature. Only this
// entry may stage new session headers while their canonical tables are pending.
template<bool Deferred,uint32_t R,uint32_t S,uint32_t H,typename Out,typename W>
static __device__ __noinline__ void window(auth::State<R,S,H>* s, const auth::Genesis<R>* genesis,
    const auth::Request* requests, uint32_t begin, uint32_t end, Out outputs, W* w,
    const VerificationFact* facts, auth::Scratch* scratch, GridGroup grid, ReceiptLease* lease,
    uint32_t prepared_slots, const GrantIndex<H>* deferred_grants) {
  auto& a = w->admit;
  if (!deferred_grants) {
    if (!grid.rank()) a.deferred_failed = 0;
    window<Deferred>(s, genesis, requests, begin, end, outputs, w, facts, scratch, grid, lease, prepared_slots);
    return;
  }
#if TC_AUTH_MERKLE_AUTHORITY
  if (!grid.rank()) a.admit_exact = 0;
#endif
  bool accepted = false;
#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
  if constexpr (!Deferred) {
    const uint32_t grants = deferred_grants->table_count;
    if (certified_nonce_prefix && !lease && !prepared_slots && !begin && end && end <= H &&
        deferred_grants->source == requests && deferred_grants->deferred_count == end &&
        !deferred_grants->deferred_bad && !deferred_grants->overflow && grants &&
        grants <= Work<R,S,H>::GRANT_TABLES && !w->trade_count && blockDim.x >= 32 && !(blockDim.x % 32)) {
      if (!grid.rank()) {
        uint32_t armed = grants;
        for (uint32_t at = 0; at < grants; ++at)
          if (deferred_grants->row_ready[at] != GrantIndex<H>::ARMED) armed = 0;
        a.mixed_grants = armed;
      }
      for (uint32_t j = grid.rank(); j < grants; j += grid.size())
        a.sorted_grants[j] = deferred_grants->grant_event[j];
      for (uint32_t i = grid.rank(); i < end; i += grid.size())
#if TC_UNIFIED
        a.control_at[i] = control_boundary(requests[i], *genesis, s->chain);
#else
        a.control_at[i] = control_boundary(requests[i], *genesis, s->market.market);
#endif
      grid.sync();
      a.sessions.build(*s, grid);
      accepted = mixed_grant_window<true>(s, genesis, requests, begin, end, outputs, w, facts, scratch, grid, lease);
    }
  }
#endif
  if (!grid.rank()) a.deferred_failed = !accepted;
  grid.sync();
}
// The record pass after the walk (prefix.cuh): every applied event recorded with its real outcome
// (auth::record: its leaf, the receipt's result, the history), then every retry answered from what it
// retries; in parallel, each event writing only its own ring slot and result, the history set last
// to the last applied event's leaf as the in-order pass leaves it. `error` set on any refusal.
template<uint32_t R,uint32_t S,uint32_t H,typename Out>
static __device__ __noinline__ void records(auth::State<R,S,H>* s, const auth::State<R,S,H>* parent, const auth::Genesis<R>* genesis,
    Out* outputs, uint32_t count, uint32_t* error, GridGroup grid) {
  if (!grid.rank()) auth::restore_transcript(*s, *parent);
  grid.sync();
  for (uint32_t i = grid.rank(); i < count; i += grid.size()) {
    auto& out = outputs[i];
    if (out.admission == auth::APPLIED && !auth::record(*s, *genesis, out.result)) atomicOr(error, 1u);
  }
  grid.sync();
  for (uint32_t i = grid.rank(); i < count; i += grid.size()) {
    auto& out = outputs[i];
    if (out.admission != auth::RETRY) continue;
    auto kept = auth::receipt_at(*s, out.result.position);
    if (kept) out.result = kept->result;
  }
  if (!grid.rank()) {
    uint32_t last = count;
    for (uint32_t i = count; i-- > 0;) if (outputs[i].admission == auth::APPLIED) { last = i; break; }
    if (last < count) for (unsigned q = 0; q < 32; ++q) s->history[q] = outputs[last].result.history[q];
    else for (unsigned q = 0; q < 32; ++q) s->history[q] = parent->history[q];
  }
  grid.sync();
}
// A plain array copied by every thread of the grid, 8 bytes a step (both 8-aligned, size a multiple of 8).
TC_FN void copy_words(const void* from, void* to, uint64_t bytes, GridGroup grid) {
  const uint64_t* f = static_cast<const uint64_t*>(from); uint64_t* t = static_cast<uint64_t*>(to);
  for (uint64_t i = grid.rank(); i < bytes / 8; i += grid.size()) t[i] = f[i];
}
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN void work_reset(Work<R,S,H>& a) {
  a.scalar_admission = 0;
  a.runs = a.par_runs = a.par_events = a.serial_events = a.barriers = a.fb_assumed = a.fb_two = a.fb_closed = a.fb_state = 0;
  for (auto& x : a.spans) x = 0;
}
#if defined(TC_WALK_DIAG) && TC_WALK_DIAG
template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void par_line(const Work<R,S,H>& a, uint32_t count) {
  printf("TCA H=%u par=1 events=%u runs=%llu par_runs=%llu par_ev=%llu ser_ev=%llu barriers=%llu fb_assumed=%llu fb_two=%llu"
         " fb_closed=%llu fb_state=%llu idx=%llu a=%llu b=%llu scan=%llu c=%llu ser=%llu\n",H,count,a.runs,a.par_runs,a.par_events,
         a.serial_events,a.barriers,a.fb_assumed,a.fb_two,a.fb_closed,a.fb_state,a.spans[0],a.spans[1],a.spans[2],a.spans[3],
         a.spans[4],a.spans[5]);
}
#endif
