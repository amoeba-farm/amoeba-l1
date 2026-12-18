// Part of admit.cuh, included only from there (inside namespace tc::parallel::wadmit; under #if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR).
// The mixed window (TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS): sparse nonces, projected grant keys and the
// mixed grant window.

#if TC_CB_NONCE_PREFIX && !TC_MAKER_SLOTS
constexpr uint32_t MIXED_UNSUPPORTED = 1, MIXED_STATIC_REFUSAL = 2;

TC_FN uint32_t preceding_grants(const uint32_t* events, uint32_t grants, uint32_t i) {
  uint32_t lo = 0, hi = grants;
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    if (events[mid] < i) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

#if TC_CB_MIXED_SPARSE_NONCE
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool mixed_sparse_nonces(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t sessions, uint64_t base,
    GridGroup grid, ReceiptLease* lease) {
  // The existing ordered walker compares in absolute receipt positions.
  if (base > UINT64_MAX - H ||
      !project_opening_receipts(s, a, begin, end, base, min(H, s->receipt_count), grid, lease))
    return false;
  const uint32_t rank = grid.rank(), lanes = grid.size();
  if (!rank) a->fallback = 0;
  for (uint32_t slot = rank; slot < 2 * H; slot += lanes) a->table[slot] = 0;
  grid.sync();
  // This table only locates equal (session slot, nonce) pairs. The first
  // insertion can be any event. The ordered walker decides which one applied.
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (key >= sessions) continue;
    const uint64_t nonce = a->nonce[i];
    uint32_t slot = ring_hash(key, 0, 0, nonce) & (2 * H - 1);
    while (true) {
      const uint32_t event = atomicCAS(&a->table[slot], 0u, i + 1);
      if (!event) break;
      if (a->key[event - 1] == key && a->nonce[event - 1] == nonce) {
#if TC_CB_FIRST_NONCE_SOURCE
        atomicMin(&a->table[slot], i + 1);
#endif
        if (!atomicExch(&a->ordered_chain[key], 1u)) atomicAdd(&a->ordered_count, 1u);
        break;
      }
      slot = (slot + 1) & (2 * H - 1);
    }
#if TC_CB_FIRST_NONCE_SOURCE
    a->first_nonce_event[i] = slot;
#endif
  }
  grid.sync();
#if TC_CB_FIRST_NONCE_SOURCE
  // The bitmap proof may reuse the hash table. Freeze the winning ordinal
  // for each affected row after all compare/exchanges have joined.
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (key < sessions && a->ordered_chain[key])
      a->first_nonce_event[i] = a->table[a->first_nonce_event[i]] - 1;
  }
  grid.sync();
#endif
  if (!a->ordered_count ||
      (!try_nonce_bitmap<true>(s, a, begin, end, sessions, grid) &&
       !try_nonce_prefix<true>(s, a, begin, end, sessions, grid))) return false;

  const uint32_t nactive = a->active_chain_count;
  for (uint32_t idx = rank; idx < nactive; idx += lanes) {
    const uint32_t key = a->active_chains[idx];
    if (key >= sessions) continue;
    a->chain_first[key] = end;
    a->chain_end[key] = begin;
  }
  grid.sync();
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (key >= sessions || !a->ordered_chain[key]) continue;
    atomicMin(&a->chain_first[key], i);
    atomicMax(&a->chain_end[key], i + 1);
  }
  grid.sync();
  for (uint32_t idx = rank / 32; idx < nactive; idx += lanes / 32) {
    const uint32_t key = a->active_chains[idx];
    if (key >= sessions) continue;
    const uint32_t first = a->chain_first[key], last = a->chain_end[key];
#if TC_CB_FIRST_NONCE_SOURCE
    if (first < last) chain<false, true>(s, a, key, begin, first, last, base, lease);
#else
    if (first < last) chain(s, a, key, begin, first, last, base, lease);
#endif
  }
  grid.sync();
  // Check old-ring visibility using true admitted positions, grants included.
  // Discard the candidate before any write if its receipt visibility remains uncertain.
  scan_admitted<false>(a, begin, end, base, false);
  grid.sync();
#if TC_CB_REFINE_RECEIPT_VISIBILITY
  refine_receipt_visibility(s, a, begin, end, sessions, base, grid, lease);
#endif
  return !a->fallback;
}
#endif

// Refused controls in the mixed window (TC_CB_REFUSED_CONTROLS) are static refusals: the sparse admission
// gives the window's positions, and the opening ring (indexed lookup) answers a stale nonce.
#if TC_CB_REFUSED_CONTROLS && TC_CB_SPARSE_ADMISSION && TC_CB_INDEX_QUERY_KEYS && TC_CB_INDEX_RECEIPT_QUERIES && \
    TC_CB_SPARSE_NONCE_CONFLICT && TC_S5C_RECEIPT_SKIP
#define TC_CB_MIXED_REFUSALS 1
#else
#define TC_CB_MIXED_REFUSALS 0
#endif

// One worker owns all operations on a pending bucket in original event order.
// Provisional positions preserve oldest-entry ordering. The commit pass uses the
// actual applied positions. A grant snapshots the bytes before consuming them.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void project_grant_keys(const auth::State<R,S,H>& s, Work<R,S,H>& a,
    const auth::Request* requests, auth::Scratch* scratch, uint32_t begin, uint32_t grants, GridGroup grid) {
  for (uint32_t idx = grid.rank(); idx < a.pending_touched_count; idx += grid.size()) {
    const uint32_t b = a.pending_touched[idx];
    uint32_t j = a.pending_head[b];
#if TC_CB_SLIM_LIVE_SINK
    auto& bucket = a.projected_buckets[b];
#else
    auto& bucket = scratch[a.sorted_grants[j]].pending_bucket;
#endif
    for (uint32_t way = 0; way < auth::PENDING_WAYS; ++way) bucket[way] = s.pending[b * auth::PENDING_WAYS + way];
    for (; j != NO_CHAIN; j = a.control_link[j]) {
      const uint32_t i = a.sorted_grants[j];
      if (a.kind[i] == auth::KEY) {
        auth::pending_bucket_part<R,S,H>(bucket, a.account[i], requests[i].bytes + auth::HEADER_BYTES,
                                         a.nonce[i], s.market.executed + (i - begin) + 1);
        continue;
      }
      const auto* hash = grant_payload(requests[i]);
      const uint32_t way = auth::pending_way(bucket, a.account[i], hash);
      uint8_t* joined = scratch[i].joined_key;
      if (way == auth::PENDING_WAYS || bucket[way].have != 3) {
        joined[0] = 0;  // this grant cannot pass the following parallel key check
        continue;
      }
      const auto& e = bucket[way];
      uint8_t digest[32];
      auth::key_hash<R,S,H>(e.part[0], e.part[1], digest);
      memcpy(joined, e.part, crypto::falcon::PUBLIC_BYTES);
      if (!same_bytes(hash, digest, 32)) joined[0] = 0;
      bucket[way] = {};
    }
  }
  grid.sync();
  // One warp checks all 512 packed coefficients of each independently snapshotted grant.
  for (uint32_t j = grid.rank() / 32; j < grants; j += grid.size() / 32) {
    const uint32_t i = a.sorted_grants[j];
    if (!falcon_grant(requests[i])) continue;
    const uint8_t* key = scratch[i].joined_key;
    bool valid = key[0] == 9;
    for (uint32_t k = threadIdx.x % 32; valid && k < crypto::falcon::DEGREE; k += 32)
      valid = crypto::falcon::fast::public_coefficient(key + 1, k) < crypto::falcon::Q;
    if (!__all_sync(0xffffffffu, valid) && !(threadIdx.x % 32)) atomicOr(&a.mixed_bad, MIXED_UNSUPPORTED);
  }
  grid.sync();
}

template<uint32_t R, uint32_t S, uint32_t H>
TC_FN uint32_t preceding_signer(const Work<R,S,H>& a, uint32_t new_grants, uint32_t before, const auth::Request& rq) {
  if (rq.length < auth::HEADER_BYTES || !before) return NO_CHAIN;
  const uint32_t account = auth::read32(rq.bytes + 72);
  const uint64_t session = auth::read64(rq.bytes + 88);
  if (new_grants <= a.SMALL_GRANTS) {
    for (uint32_t k = 0; k < new_grants; ++k) {
      const uint32_t j = a.small_grants[k];
      if (j >= before) break;
      const uint32_t i = a.sorted_grants[j];
      if (a.account[i] == account && a.nonce[i] == session) return j;
    }
    return NO_CHAIN;
  }
  uint32_t h = ring_hash(account, 0, session, 0) & (2 * H - 1);
  for (;;) {
    if (!a.table[h]) return NO_CHAIN;
    const uint32_t j = a.table[h] - 1, i = a.sorted_grants[j];
    if (j < before && a.account[i] == account && a.nonce[i] == session) return j;
    h = (h + 1) & (2 * H - 1);
  }
}
// Grants append sessions, revocations mark opening slots, and KEY parts update
// their pending buckets. Assign virtual slots by input rank before checking trades. Any doubt leaves the entire tape
// to ordinary admission from the untouched opening bank.
// With TC_CB_MIXED_REFUSALS, a control refused at its place (UNKNOWN_ACCOUNT, BAD_SIGNATURE, a root nonce below
// the opening cursor, a nonce another control of this window took, a nonce gap) is a static refusal: it takes
// no position and changes nothing, and `grants` below counts the controls kept (applied) only.
template<bool PendingGrants = false, uint32_t R, uint32_t S, uint32_t H, typename Out, typename W>
static __device__ __noinline__ bool mixed_grant_window(auth::State<R,S,H>* s,
    const auth::Genesis<R>* genesis, const auth::Request* requests, uint32_t begin, uint32_t end,
    Out outputs, W* w, const VerificationFact* facts, auth::Scratch* scratch, GridGroup grid,
    ReceiptLease* lease, bool cached_falcon_parses = false) {
  using A = Work<R,S,H>;
  auto& a = w->admit;
  const uint32_t rank = grid.rank(), lanes = grid.size(), controls = a.mixed_grants;
  const uint32_t count = end - begin, opening = s->session_count, first_trade = w->trade_count;
  const uint64_t base = s->market.executed;
  constexpr bool refusals = TC_CB_MIXED_REFUSALS && !PendingGrants;
  // A market with a deprecated scheme (auth.cuh scheme_deprecated) refuses controls in another order: not this window's.
  if (!controls || controls > H || !auth::consistent(*s) || s->deprecated ||
      count > H || count > UINT64_MAX - base) return false;
#if TC_LIST_STREAM && !TC_UNIFIED
  if (s->market.market == settle::LIST_STREAM) return false;
#endif
#if TC_SETTLEMENT && !TC_UNIFIED
  if (s->settle.record.phase != settle::PHASE_OPEN) return false;
#endif
  if (!rank) {
    a.mixed_bad = a.mixed_precheck_bad = a.mixed_controls_bad = 0;
    a.cap_grants = a.cap_bad = 0;
    a.pending_touched_count = 0;
    a.mixed_new_grants = a.mixed_falcon = a.mixed_pending = a.virtual_count = 0;
    a.mixed_revokes = 0;
    a.mixed_refused = a.mixed_stale = a.mixed_undecided = 0;
    for (uint32_t gap = (!PendingGrants && controls == count) ? 0 : controls >> 1; gap; gap >>= 1) {
      for (uint32_t j = gap; j < controls; ++j) {
        const uint32_t event = a.sorted_grants[j];
        uint32_t k = j;
        while (k >= gap && a.sorted_grants[k - gap] > event) {
          a.sorted_grants[k] = a.sorted_grants[k - gap];
          k -= gap;
        }
        a.sorted_grants[k] = event;
      }
    }
  }
  if (!PendingGrants && controls == count)
    for (uint32_t j = rank; j < controls; j += lanes) a.sorted_grants[j] = begin + j;
  grid.sync();
  // Verify every control's wire parse, key proof, Falcon fact binding, and
  // opening session lookup in parallel across the grid before assigning
  // ordered root cursors and session slots on rank 0.
  for (uint32_t j = rank; j < controls; j += lanes) {
    const uint32_t i = a.sorted_grants[j];
    if constexpr (PendingGrants) {
      if (i >= end || !a.control_at[i] || (j && a.sorted_grants[j - 1] == i)) {
        atomicOr(&a.mixed_precheck_bad, 1u); continue;
      }
    }
    const auto& request = requests[i];
    // exec_facts owns this frame and scratch row through admission. Other
    // callers without a cached parse use the wire parser.
    const bool cached = cached_falcon_parses && facts[i].profile == 1;
    auth::Parsed p;
    if (cached) p = scratch[i].parsed;
    const bool parsed_ok = (cached || auth::parse(request.bytes, request.length, p)) && p.account < R;
    const bool keyed = !PendingGrants && parsed_ok && p.kind == auth::GRANT_KEYED;
    const bool is_grant = parsed_ok && (p.kind == auth::GRANT || keyed);
    const bool falcon = keyed && p.body[0] == auth::SCHEME_FALCON;
    const bool is_revoke = !PendingGrants && parsed_ok && p.kind == auth::REVOKE;
    const bool is_key = !PendingGrants && parsed_ok && p.kind == auth::KEY;
    // The account's root key: its genesis root or the key an OPEN installed (auth.cuh root_key); null for a keyless
    // slot, or an opened one whose key bytes here are not the ones the state names (apply_with: CORRUPT_STATE).
    const uint8_t* rkey = parsed_ok ? auth::root_key(*s, *genesis, p.account) : nullptr;
    // A Falcon grant is apply_with's alone (the term's Falcon key count and the per-account Falcon cap,
    // auth::session_caps_reached), as is a keyed grant of any scheme but Ed25519.
    if (keyed && (opening == S || p.body[0] != auth::SCHEME_ED25519 ||
                  auth::root_slh(*s, *genesis, p.account) || auth::r_committed(request.bytes))) {
      atomicOr(&a.mixed_precheck_bad, MIXED_UNSUPPORTED); continue;
    }
    if (!is_grant && !is_revoke && !is_key) {
      atomicOr(&a.mixed_precheck_bad, 1u); continue;
    }
    if (is_key) {
      // A KEY always applies (apply_key: unsigned, no nonce; coordinator's review M1: no barrier): its position,
      // its receipt (root 2) and its part in the pending table, which the window applies in order once its
      // positions are known (below). control_is_revoke 2: a KEY.
      a.control_is_revoke[j] = 2; a.final_cursor[j] = 0; a.control_slot[j] = 0; a.grant_cursor[j] = {};
      a.key[i] = NO_CHAIN; a.adm[i] = auth::APPLIED; a.assume[i] = 0;
      a.account[i] = p.account; a.nonce[i] = p.nonce; a.session[i] = 0; a.kind[i] = auth::KEY;
      continue;
    }
    if constexpr (refusals) {
      // apply_with's order: a keyless slot, then the root signature, then the nonce rules (the ring first).
      uint32_t refusal = PASS;
      if (!auth::root_keyed(*s, p.account)) refusal = auth::UNKNOWN_ACCOUNT;
      else if (!rkey) refusal = auth::CORRUPT_STATE;
      else if (!fact_verify(facts[i], true, rkey, &request, p, scratch[i])) refusal = auth::BAD_SIGNATURE;
      else if (!s->roots[p.account].exhausted && p.nonce < s->roots[p.account].next) refusal = auth::ALREADY_EXECUTED;
      if (refusal != PASS) {
        a.control_at[i] = uint8_t(a.control_at[i] | CONTROL_REFUSED);
        a.key[i] = NO_CHAIN; a.code[i] = a.adm[i] = refusal; a.ring[i] = 0; a.assume[i] = 0; a.match[i] = 0;
        a.account[i] = p.account; a.nonce[i] = p.nonce; a.session[i] = 0; a.kind[i] = p.kind; a.flags[i] = 2;
        if (refusal == auth::ALREADY_EXECUTED) {
          // Provisional: the opening ring (looked up below) may answer RETRY or NONCE_CONFLICT.
          a.match[i] = STALE_CONTROL;
          a.nonce_order[atomicAdd(&a.mixed_stale, 1u)] = i;
        }
        atomicAdd(&a.mixed_refused, 1u);
        continue;
      }
    } else if (!auth::root_keyed(*s, p.account) || !rkey) {
      atomicOr(&a.mixed_precheck_bad, 1u); continue;
    }
    // A paired root's grant or revocation opens a backup context (apply_with), and one with an R commitment of a
    // Falcon-only root is MALFORMED there: neither is this window's.
    if (auth::root_slh(*s, *genesis, p.account) || auth::r_committed(request.bytes) || s->deprecated) {
      atomicOr(&a.mixed_precheck_bad, 1u); continue;   // (and a market with a deprecated scheme: apply_with decides)
    }
    if (is_grant) {
      bool verified;
      if constexpr (PendingGrants) {
        verified = facts[i].valid && fact_matches(facts[i], true, rkey, request);
      } else if (falcon) {
        verified = fact_verify(facts[i], true, rkey, &request, p, scratch[i]);
      } else {
        const auto* granted = grant_payload(request);
#if TC_CB_LAZY_KEY_TABLES
        const uint32_t gslot = a.prepared_grant[i];
        const bool key_ok =
            (facts[i].grant_table && crypto::ed25519::fast::matches(granted, 32, *facts[i].grant_table)) ||
            (gslot < A::GRANT_TABLES && same_bytes(a.grant_keys[gslot], granted, 32));
        verified = key_ok && fact_verify(facts[i], true, rkey, &request, p, scratch[i]);
#else
        const auto* table = prepared_table(a, facts[i], i);
        verified = table && crypto::ed25519::fast::matches(granted, 32, *table) &&
            fact_verify(facts[i], true, rkey, &request, p, scratch[i]);
#endif
      }
      if (!verified || fact_session(*s, p, &a.sessions) != S) {
        atomicOr(&a.mixed_precheck_bad, 1u); continue;
      }
      a.control_is_revoke[j] = 0;
      a.key[i] = NO_CHAIN;
      a.adm[i] = auth::APPLIED;
#if TC_CB_MIXED_SPARSE_NONCE
      a.assume[i] = 0;
#endif
      a.account[i] = p.account; a.nonce[i] = p.nonce; a.session[i] = 0; a.kind[i] = p.kind;
    } else {
      // REVOKE of an existing opening session (canonical strict path only).
      const bool verified = fact_verify(facts[i], true, rkey, &request, p, scratch[i]);
      const uint32_t rev_slot = verified ? fact_session(*s, p, &a.sessions) : S;
      if (!verified || rev_slot >= opening) {
        atomicOr(&a.mixed_precheck_bad, 1u); continue;
      }
      a.control_is_revoke[j] = 1;
      a.control_slot[j] = rev_slot;
      a.key[i] = NO_CHAIN;
      a.adm[i] = auth::APPLIED;
#if TC_CB_MIXED_SPARSE_NONCE
      a.assume[i] = 0;
#endif
      a.account[i] = p.account; a.nonce[i] = p.nonce; a.session[i] = 0; a.kind[i] = auth::REVOKE;
    }
  }
  grid.sync();
  if (a.mixed_precheck_bad) return false;
  // The per-account session cap (auth::session_caps_reached, NO_FREE_SLOT): this window installs a grant only where the
  // cap cannot bind, so its outcome is apply_with's. Each grant's account's live sessions in the opening table, plus every
  // control of the window, must stay below the cap; else apply_with decides the window (so it does for a window of more
  // than CAP_CONTROLS controls that holds a grant). Decided from the state and the requests alone.
  {
    constexpr uint32_t CAP_CONTROLS = 32;
    for (uint32_t j = rank; j < controls; j += lanes) {
      a.cap_live[j] = 0;
      if (!a.control_is_revoke[j]) atomicOr(&a.cap_grants, 1u);
    }
    grid.sync();
    if (a.cap_grants) {
      if (controls > CAP_CONTROLS) return false;
      const uint64_t pairs = uint64_t(controls) * opening;
      for (uint64_t x = rank; x < pairs; x += lanes) {
        const uint32_t j = uint32_t(x / opening), v = uint32_t(x % opening);
        if (a.control_is_revoke[j]) continue;
        const auto& held = s->sessions[v];
        if (held.active && held.account == a.account[a.sorted_grants[j]]) atomicAdd(&a.cap_live[j], 1u);
      }
      grid.sync();
      for (uint32_t j = rank; j < controls; j += lanes)
        if (!a.control_is_revoke[j] && a.cap_live[j] + controls >= auth::SESSION_ACCOUNT_CAP) atomicOr(&a.cap_bad, 1u);
      grid.sync();
      if (a.cap_bad) return false;
    }
  }
  if (!rank) {
    const uint32_t g_epoch = ++a.chain_epoch;
    if (!g_epoch) {
      for (uint32_t r = 0; r < R; ++r) a.chain_stamp[S + r] = 0;
      a.chain_epoch = 1;
    }
    const uint32_t stamp_val = a.chain_epoch;
    for (uint32_t j = 0; j < controls; ++j) {
      const uint32_t i = a.sorted_grants[j];
      if (refusals && (a.control_at[i] & CONTROL_REFUSED)) continue;
      if (a.control_is_revoke[j] == 2) continue;  // a KEY: no root nonce
      const uint32_t account = a.account[i];
      const uint64_t nonce = a.nonce[i];
      const bool stamped = a.chain_stamp[S + account] == stamp_val;
      const uint32_t prior = stamped ? a.chain_first[S + account] : NO_CHAIN;
      auto cursor = stamped ? a.grant_cursor[prior] : s->roots[account];
      if (refusals && !cursor.exhausted && nonce != cursor.next) {
        // Refused at its place: a nonce an earlier control of this window took (its receipt is in the ring:
        // RETRY if this is the same request, else NONCE_CONFLICT), or a gap (NONCE_GAP). Precheck sent every
        // nonce below the opening cursor to the ring, so a lower nonce here is one of this window's.
        uint32_t source = 0;
        if (nonce < cursor.next) {
          for (uint32_t q = prior; q != NO_CHAIN; q = a.control_link[q])
            if (a.nonce[a.sorted_grants[q]] == nonce) { source = a.sorted_grants[q] + 1; break; }
          if (!source) { a.mixed_controls_bad = 1; break; }
        }
        a.control_at[i] = uint8_t(a.control_at[i] | CONTROL_REFUSED);
        a.key[i] = NO_CHAIN; a.code[i] = a.adm[i] = source ? auth::NONCE_CONFLICT : auth::NONCE_GAP;
        a.match[i] = source; a.ring[i] = 0; a.flags[i] = 2;
        ++a.mixed_refused;
        continue;
      }
      if (stamped) a.final_cursor[prior] = 0;
      if (!a.control_is_revoke[j]) {
        if (a.mixed_new_grants >= S - opening) { a.mixed_controls_bad = 1; break; }
        if (cursor.exhausted || nonce != cursor.next || nonce < cursor.revoked) { a.mixed_controls_bad = 1; break; }
        auth::consume(cursor);
        a.grant_cursor[j] = cursor;
        a.final_cursor[j] = 1;
        a.control_slot[j] = opening + a.mixed_new_grants++;
        if (falcon_grant(requests[i])) ++a.mixed_falcon;
      } else {
        if (a.mixed_revokes >= A::MAX_MIXED_REVOKES) { a.mixed_controls_bad = 1; break; }
        if (cursor.exhausted || nonce != cursor.next) { a.mixed_controls_bad = 1; break; }
        cursor.revoked = nonce + 1;
        auth::consume(cursor);
        a.grant_cursor[j] = cursor;
        a.final_cursor[j] = 1;
        a.revoke_event[a.mixed_revokes] = i;
        a.revoke_slot[a.mixed_revokes] = a.control_slot[j];
        ++a.mixed_revokes;
      }
      a.control_link[j] = prior;
      a.chain_stamp[S + account] = stamp_val;
      a.chain_first[S + account] = j;
    }
    // The kept controls only, in event order (each one's per-control words move with it).
    uint32_t kept = 0, small_count = 0;
    for (uint32_t j = 0; !a.mixed_controls_bad && j < controls; ++j) {
      const uint32_t i = a.sorted_grants[j];
      if (refusals && (a.control_at[i] & CONTROL_REFUSED)) continue;
      if (kept != j) {
        a.sorted_grants[kept] = i;
        a.control_is_revoke[kept] = a.control_is_revoke[j];
        a.control_slot[kept] = a.control_slot[j];
        a.grant_cursor[kept] = a.grant_cursor[j];
        a.final_cursor[kept] = a.final_cursor[j];
      }
      if (a.mixed_new_grants <= A::SMALL_GRANTS && !a.control_is_revoke[kept]) a.small_grants[small_count++] = kept;
      if (a.control_is_revoke[kept] == 2 || falcon_grant(requests[i])) {
        // Initialize exactly the heads the reverse pass will link, even if
        // the previous mixed window fell back before committing its work.
        a.mixed_pending = 1;
        a.pending_head[a.account[i] % auth::PENDING_BUCKETS] = NO_CHAIN;
      }
      ++kept;
    }
    if (a.mixed_pending) {
      // Reverse insertion gives each bucket its own stream-ordered chain for projection and commit.
      for (uint32_t j = kept; j-- > 0;) {
        const uint32_t i = a.sorted_grants[j];
        if (a.kind[i] != auth::KEY && !falcon_grant(requests[i])) continue;
        const uint32_t bucket = a.account[i] % auth::PENDING_BUCKETS;
        if (a.pending_head[bucket] == NO_CHAIN) a.pending_touched[a.pending_touched_count++] = bucket;
        a.control_link[j] = a.pending_head[bucket];
        a.pending_head[bucket] = j;
      }
    }
#if TC_VERIFY_ONCE
    a.virtual_memo_lookup = a.mixed_falcon && atomicAdd(&tc_vonce_counts[0], 0ull) != 0;
#else
    a.virtual_memo_lookup = false;
#endif
    a.mixed_kept = kept;
    if (refusals && a.mixed_refused && !a.mixed_controls_bad) a.mixed_bad = MIXED_STATIC_REFUSAL;
  }
  grid.sync();
  if (a.mixed_controls_bad) return false;
  const uint32_t new_grants = a.mixed_new_grants;
  const uint32_t num_revokes = a.mixed_revokes;
  const uint32_t grants = a.mixed_kept, refused = a.mixed_refused, stale = a.mixed_stale;
#if TC_CB_MIXED_REFUSALS
  if (refusals && stale) {
    // The opening ring's entry for each stale control's (account, root, nonce) (at most one: a root nonce is
    // used once), the lookup the sparse receipt path makes; its table is cleared after.
    if (lease && !can_cover<H>(*lease, base, 0)) return false;
    intersect_receipt_queries(s, &a, stale, min(H, s->receipt_count), grid, lease);
    grid.sync();
    for (uint32_t slot = rank; slot < 2 * H; slot += lanes) a.table[slot] = 0;
    grid.sync();
  }
#endif
  if (new_grants > A::SMALL_GRANTS) {
    for (uint32_t slot = rank; slot < 2 * H; slot += lanes) a.table[slot] = 0;
    grid.sync();
    for (uint32_t j = rank; j < grants; j += lanes) {
      if (a.control_is_revoke[j]) continue;
      const uint32_t grant = a.sorted_grants[j];
      uint32_t h = ring_hash(a.account[grant], 0, a.nonce[grant], 0) & (2 * H - 1);
      while (atomicCAS(&a.table[h], 0u, j + 1) != 0u) h = (h + 1) & (2 * H - 1);
    }
    grid.sync();
  }

  if (a.mixed_falcon) {
    project_grant_keys(*s, a, requests, scratch, begin, grants, grid);
    if (a.mixed_bad & MIXED_UNSUPPORTED) return false;
    // Reuse the idle active-chain list until nonce admission starts. The
    // grant ordinal binds the verdict to this exact appended slot and key.
    for (uint32_t i = begin + rank; i < end; i += lanes) {
      const uint32_t before = preceding_grants(a.sorted_grants, grants, i);
      a.k[i] = before;
      if (a.control_at[i]) continue;
      const uint32_t j = preceding_signer(a, new_grants, before, requests[i]);
      a.flags[i] = j;
      if (j == NO_CHAIN) continue;
      const uint32_t grant = a.sorted_grants[j];
      if (!falcon_grant(requests[grant])) continue;
      const auto start = start_falcon(scratch[grant].joined_key, requests[i], scratch[i], a.virtual_memo_lookup,
                                      cached_falcon_parses && facts[i].profile == FALCON_SESSION_PROFILE);
      a.code[i] = start == FalconStart::remembered;
      if (start == FalconStart::decoded) a.active_chains[atomicAdd(&a.virtual_count, 1u)] = i;
    }
    grid.sync();
    if (a.virtual_count) {
      for (uint32_t j = rank / 32; j < a.virtual_count; j += lanes / 32) {
        const uint32_t i = a.active_chains[j], grant = a.sorted_grants[a.flags[i]];
        const bool valid = finish_falcon(scratch[grant].joined_key, scratch[i], a.virtual_memo_lookup);
        if (!(rank % 32)) a.code[i] = valid;
      }
      grid.sync();
    }
  }
  for (uint32_t i = begin + grid.task_rank(); i < end; i += lanes) {
    const uint32_t before = a.mixed_falcon ? a.k[i] : preceding_grants(a.sorted_grants, grants, i);
    a.k[i] = before;
    if constexpr (PendingGrants) {
      if (bool(a.control_at[i]) != (before < grants && a.sorted_grants[before] == i)) {
        atomicOr(&a.mixed_bad, 1u); continue;
      }
    }
    if (a.control_at[i]) continue;
    const auto& rq = requests[i];
    uint32_t slot = S;
    int virtual_falcon = -1;
    typename VirtualGrantSigner<PendingGrants>::Key virtual_signer = nullptr;
    const uint32_t j = !new_grants ? NO_CHAIN : a.mixed_falcon ? a.flags[i] : preceding_signer(a, new_grants, before, rq);
    if (j != NO_CHAIN) {
      const uint32_t grant = a.sorted_grants[j];
      slot = a.control_slot[j];
      if (falcon_grant(requests[grant])) virtual_falcon = a.code[i];
      else {
#if TC_CB_LAZY_KEY_TABLES
        virtual_signer = grant_payload(requests[grant]);
#else
        if constexpr (PendingGrants) virtual_signer = grant_payload(requests[grant]);
        else virtual_signer = prepared_table(a, facts[grant], grant);
#endif
      }
    }
    admit_static<PendingGrants>(s, genesis, &rq, &facts[i], &scratch[i], &a, i, false, slot, virtual_signer, virtual_falcon);
    if (slot == S && num_revokes && a.key[i] < opening) {
      const uint32_t tslot = a.key[i];
      for (uint32_t rv = 0; rv < num_revokes && a.revoke_event[rv] < i; ++rv) {
        if (a.revoke_slot[rv] == tslot) { a.flags[i] |= 1u; break; }
      }
    }
    if constexpr (TC_CB_SPARSE_ADMISSION) {
      // The ordinary path used the exact signer at this position. A pending
      // grant may carry an unresolved row only after an exact session lookup
      // also found no signer, including all preceding virtual grants.
      bool definitive = !PendingGrants ||
          (TC_CB_SPARSE_UNRESOLVED_TRADE && facts[i].profile == 0 && a.code[i] == auth::UNKNOWN_SESSION);
#if TC_CB_PREVERIFY_NONCE_CONTENDERS
      if constexpr (PendingGrants) {
        const auto& fact = facts[i];
        if (a.code[i] == auth::BAD_SIGNATURE && !virtual_signer && fact.profile == 2 &&
#if TC_CB_ADAPTIVE_OPENING_VERIFY
            fact.verified_opening_trade &&
#endif
            !fact.valid && fact.session < opening) {
          const auto& session = s->sessions[fact.session];
          auth::Parsed parsed;
          if (auth::parse(rq.bytes, rq.length, parsed) && parsed.kind == auth::TRADE &&
              parsed.account == session.account && parsed.session == session.id &&
              fact_matches(fact, false, session.key, rq)) {
#if TC_CB_ADAPTIVE_OPENING_VERIFY
            // This job resolved the exact wire and opening signer before admission.
            definitive = true;
#else
            // A provisional admission failure alone cannot authorize a refusal.
            // Check the actual immutable opening signer and exact bytes independently.
            auth::ScalarVerification verifier;
#if TC_CB_LAZY_KEY_TABLES
            definitive = !verifier.verify(false, session.key, rq.bytes, rq.length, parsed,
                                          scratch[i], auth::lazy_table_if_hot(fact.session, session.key));
#else
            definitive = !verifier.verify(false, session.key, rq.bytes, rq.length, parsed,
                                          scratch[i], &session.table);
#endif
#endif
          }
        }
      }
#endif
      if (definitive && a.key[i] == NO_CHAIN && a.code[i] != PASS) {
        atomicOr(&a.mixed_bad, MIXED_STATIC_REFUSAL);
        continue;
      }
    }
    if (a.key[i] >= opening + new_grants || a.kind[i] != auth::TRADE) atomicOr(&a.mixed_bad, MIXED_UNSUPPORTED);
  }
  grid.sync();
  const uint32_t mixed_status = a.mixed_bad;
  if (mixed_status & MIXED_UNSUPPORTED) return false;
  const uint32_t sessions = opening + new_grants;
  compact_active_chains(s, &a, begin, end, grid, sessions);
  bool sparse_nonces = false;
  if (!try_nonce_bitmap(s, &a, begin, end, sessions, grid, true) &&
      ((TC_CB_SPARSE_ADMISSION && ((a.nonce_phase1_bad | a.nonce_bitmap_bad) & NONCE_NOT_ALL_APPLIED)) ||
       !try_nonce_prefix(s, &a, begin, end, sessions, grid))) {
#if TC_CB_MIXED_SPARSE_NONCE
    sparse_nonces = mixed_sparse_nonces(s, &a, begin, end, sessions, base, grid, lease);
#endif
    if (!sparse_nonces) return false;
  }
  const bool sparse = sparse_nonces || (TC_CB_SPARSE_ADMISSION && (mixed_status & MIXED_STATIC_REFUSAL));
  if (sparse && !sparse_nonces) {
    scan_admitted<false>(&a, begin, end, base, true);
    grid.sync();
  }
  const uint32_t applied = sparse ? a.applied : count;
  if (lease && !can_cover<H>(*lease, base, applied)) return false;

#if TC_CB_MIXED_SPARSE_NONCE
  if (sparse_nonces) {
    for (uint32_t i = begin + rank; i < end; i += lanes) {
      if (a.adm[i] != auth::RETRY) continue;
      const uint32_t match = a.match[i];
      if (match & FROM_RING) outputs[i].result = opening_receipt<H>(s->receipts, match & ~FROM_RING, lease).result;
      else {
        const uint32_t source = match - 1;
        // The real outcome is installed by the canonical record pass. This
        // position names a receipt that cannot wrap within this window.
        auth::Result result = {};
        result.position = base + a.k[source] + 1;
        result.kind = a.kind[source]; result.trade.position = result.position;
        outputs[i].result = result;
      }
    }
    grid.sync();
  }
#endif

#if TC_CB_MIXED_REFUSALS
  if (refusals && refused) {
    // The refused controls' answers, now that every event's place (a.k) is known; before any state write.
    // A stale nonce: the opening ring's entry while no event of this window has reused its slot (RETRY with its
    // result when it is this request, else NONCE_CONFLICT), else ALREADY_EXECUTED. A nonce of this window's
    // control `source`: its receipt is in the ring (RETRY with its result, as the record pass below makes it,
    // when it is the same request; else NONCE_CONFLICT).
    for (uint32_t i = begin + rank; i < end; i += lanes) {
      if (!(a.control_at[i] & CONTROL_REFUSED)) continue;
      auto&& out = outputs[i];
      out.result = {};
      const uint32_t m = a.match[i];
      if (!m) continue;  // UNKNOWN_ACCOUNT, BAD_SIGNATURE, NONCE_GAP
      uint8_t id[32];
      request_id(requests[i].bytes, auth::HEADER_BYTES + auth::body_size(auth::Kind(a.kind[i])), id);
      if (m == STALE_CONTROL) {
        const uint32_t r = a.ring[i];
        if (!r) continue;
        if (r == MANY) { atomicOr(&a.mixed_undecided, 1u); continue; }
        if (slot_reused_at<H>(base, r - 1) <= base + a.k[i]) continue;  // overwritten before its turn
        const auth::Receipt& old = opening_receipt<H>(s->receipts, r - 1, lease);
        if (auth::equal(old.request, id, 32)) { a.adm[i] = auth::RETRY; out.result = old.result; }
        else a.adm[i] = auth::NONCE_CONFLICT;
      } else {
        const uint32_t e = m - 1;
        uint8_t source[32];
        request_id(requests[e].bytes, auth::HEADER_BYTES + auth::body_size(auth::Kind(a.kind[e])), source);
        if (!auth::equal(source, id, 32)) continue;  // NONCE_CONFLICT
        auth::Result r = {};
        r.position = base + a.k[e] + 1; r.kind = a.kind[e]; r.trade.position = r.position;
        if (!auth::control_leaf(r, source)) { atomicOr(&a.mixed_undecided, 1u); continue; }
        for (uint32_t b = 0; b < 32; ++b) r.history[b] = r.trade.digest[b];
        a.adm[i] = auth::RETRY; out.result = r;
      }
    }
    grid.sync();
    const bool undecided = a.mixed_undecided != 0;
    grid.sync();
    if (undecided) return false;
  }
#endif

  if (a.mixed_falcon) {
    // Applied grants no longer need a receipt lookup. Keep the reservation version there
    // so control_link continues to describe the pending buckets until commit.
    for (uint32_t j = rank; j < grants; j += lanes) {
      const uint32_t i = a.sorted_grants[j];
      if (falcon_grant(requests[i]) &&
          !auth::falcon_key_reserve(a.control_slot[j], 0, grant_payload(requests[i]), a.ring[i]))
        atomicOr(&a.mixed_bad, MIXED_UNSUPPORTED);
    }
    grid.sync();
    const bool failed = a.mixed_bad & MIXED_UNSUPPORTED;
    for (uint32_t j = rank; j < grants; j += lanes) {
      const uint32_t i = a.sorted_grants[j];
      if (!falcon_grant(requests[i]) || a.ring[i] == auth::FALCON_ALREADY_STORED) continue;
      const uint32_t slot = a.control_slot[j], version = a.ring[i];
      if (failed) atomicExch(&auth::falcon_key_ptr(slot, 0)->version, version);
      else auth::falcon_key_publish(slot, 0, version, grant_payload(requests[i]), scratch[i].joined_key);
    }
    grid.sync();
    if (failed) return false;
  }

#if TC_CB_LAZY_KEY_TABLES
  if constexpr (!PendingGrants) for (uint32_t j = rank; j < grants; j += lanes) {
    if (a.control_is_revoke[j]) continue;
    const uint32_t event = a.sorted_grants[j];
    if (falcon_grant(requests[event])) continue;
    const uint32_t dst_slot = a.control_slot[j];
    const uint32_t gslot = a.prepared_grant[event];
    if (gslot < A::GRANT_TABLES) {
      auth::lazy_install_point(dst_slot, a.grant_keys[gslot], a.grant_points[gslot]);
    } else if (facts[event].grant_table) {
      // GrantIndex::build already proved prime-order membership for this key;
      // canonical_key_point recovers -A without repeating [L](-A).
      const auto* key_bytes = grant_payload(requests[event]);
      crypto::ed25519::ref10::ge_p3 pt;
      if (crypto::ed25519::canonical_key_point(key_bytes, pt, scratch[event].ed))
        auth::lazy_install_point(dst_slot, key_bytes, pt);
    } else {
      const auto* key_bytes = grant_payload(requests[event]);
      crypto::ed25519::ref10::ge_p3 pt;
      if (crypto::ed25519::public_key_point(key_bytes, pt, scratch[event].ed))
        auth::lazy_install_point(dst_slot, key_bytes, pt);
    }
  }
#else
  static_assert(sizeof(auth::SessionTable) % sizeof(uint32_t) == 0);
  constexpr uint32_t table_words = sizeof(auth::SessionTable) / sizeof(uint32_t);
  if constexpr (!PendingGrants) for (uint32_t i = rank; i < grants * table_words; i += lanes) {
    const uint32_t g = i / table_words;
    if (a.control_is_revoke[g]) continue;
    const uint32_t event = a.sorted_grants[g];
    if (falcon_grant(requests[event])) continue;
    const auto* source = reinterpret_cast<const uint32_t*>(prepared_table(a, facts[event], event));
    auto* dest = reinterpret_cast<uint32_t*>(&s->sessions[a.control_slot[g]].table);
    dest[i % table_words] = source[i % table_words];
  }
#endif
  for (uint32_t j = rank; j < grants; j += lanes) {
    const uint32_t key = a.control_slot[j], event = a.sorted_grants[j], account = a.account[event];
    if (a.control_is_revoke[j] == 2) {
      // a KEY: its part goes into the pending table below
    } else if (a.control_is_revoke[j]) {
      s->sessions[key].active = 0;
    } else {
      auto& session = s->sessions[key];
      session.account = account; session.active = 1; session.id = a.nonce[event];
      session.granted_at = base + (sparse ? a.k[event] : event - begin) + 1;
      session.nonce = {};
      session.pad_align = falcon_grant(requests[event]) ? auth::SCHEME_FALCON : 0;
      const auto* key_bytes = grant_payload(requests[event]);
      for (uint32_t b = 0; b < 32; ++b) session.key[b] = key_bytes[b];
    }
    if (a.final_cursor[j]) s->roots[account] = a.grant_cursor[j];
  }
  grid.sync();
  const uint32_t nactive_out = a.active_chain_count;
  for (uint32_t idx = rank; idx < nactive_out; idx += lanes) {
    const uint32_t key = a.active_chains[idx];
    if (key < sessions && a.walked[key]) s->sessions[key].nonce = {a.top[key], a.used[key]};
  }
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    auto&& out = outputs[i];
    if (sparse && a.adm[i] != auth::APPLIED) {
      out.admission = auth::Admission(a.adm[i]);
      // (A refused control's result was set above.)
      if (!(a.control_at[i] & CONTROL_REFUSED) && (!sparse_nonces || out.admission != auth::RETRY)) out.result = {};
      finish_output(outputs, i);
      continue;
    }
    const uint32_t prior_applied = sparse ? a.k[i] : i - begin;
    const uint64_t position = base + prior_applied + 1;
    const bool control = a.control_at[i];
    out.admission = auth::APPLIED;
    out.result = {}; out.result.position = position; out.result.kind = a.kind[i];
    out.result.trade.position = position;
    auto& receipt = s->receipts[(position - 1) % H];
    // A KEY's receipt has root 2 (apply_key: no retry ever matches it).
    receipt = {}; receipt.account = a.account[i]; receipt.root = control ? (a.kind[i] == auth::KEY ? 2u : 1u) : 0u;
    receipt.session = a.session[i]; receipt.nonce = a.nonce[i];
    if (control) {
      const auto& rq = requests[i];
      request_id(rq.bytes, auth::HEADER_BYTES + auth::body_size(auth::Kind(a.kind[i])), receipt.request);
      if (!auth::control_leaf(out.result, receipt.request)) {
        out.admission = auth::CORRUPT_STATE;
        if constexpr (PendingGrants) atomicOr(&a.mixed_bad, 1u);
      }
      for (uint32_t b = 0; b < 32; ++b) out.result.history[b] = out.result.trade.digest[b];
    } else {
      const uint32_t prior_controls = sparse ? preceding_grants(a.sorted_grants, grants, i) : a.k[i];
      const uint32_t trade = first_trade + prior_applied - prior_controls;
      w->trades[trade] = a.trade[i]; w->positions[trade] = position; w->trade_to_event[trade] = i;
#if TC_COLLATERAL
      if (a.kind[i]==auth::CASH) {
        receipt.cash_op=a.trade[i].op;
      }
#endif
      for (uint32_t b = 0; b < 32; ++b) receipt.request[b] = w->requests[trade][b] = a.id[i][b];
    }
    finish_output(outputs, i);
    receipt.result = out.result;
  }
  grid.sync();
  if constexpr (PendingGrants) {
    if (a.mixed_bad & MIXED_UNSUPPORTED) return false;
  }
  if (a.mixed_pending) {
    for (uint32_t idx = rank; idx < a.pending_touched_count; idx += lanes) {
      const uint32_t b = a.pending_touched[idx];
      auto* bucket = s->pending + b * auth::PENDING_WAYS;
      for (uint32_t j = a.pending_head[b]; j != NO_CHAIN; j = a.control_link[j]) {
        const uint32_t event = a.sorted_grants[j], account = a.account[event];
        if (a.kind[event] == auth::KEY)
          auth::pending_bucket_part<R,S,H>(bucket, account, requests[event].bytes + auth::HEADER_BYTES,
                                           a.nonce[event], base + (sparse ? a.k[event] : event - begin) + 1);
        else
          bucket[auth::pending_way(bucket, account, grant_payload(requests[event]))] = {};
      }
    }
    grid.sync();
  }
  if (!rank) {
#if TC_SETTLEMENT && TC_FORMAT_B
    auth::settle_rebase(*s);
#endif
    s->market.executed = base + applied;
    s->receipt_count = min(H, s->receipt_count + applied);
    s->session_count = sessions;
    if (applied) {
      const auto& last = sparse ? s->receipts[(base + applied - 1) % H].result : outputs[end - 1].result;
      for (uint32_t b = 0; b < 32; ++b) s->history[b] = last.history[b];
    }
    w->trade_count = first_trade + applied - grants;
    w->applications += count;
    ++a.runs; ++a.par_runs; a.par_events += count;
    atomicAdd(&stats[0], 1ull); atomicAdd(&stats[1], 1ull); atomicAdd(&stats[2], (unsigned long long)count);
    nonce_fast_events += applied - grants;
  }
  grid.sync();
  if (lease && lease->parent) lease->covered += applied;
  return true;
}
#endif

