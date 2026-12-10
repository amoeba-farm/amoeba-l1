// Part of admit.cuh, included only from there (inside namespace tc::parallel::wadmit; under #if defined(TC_ADMIT_PAR) && TC_ADMIT_PAR).
// The opening receipts and the indexed receipt queries, stage B (chain: one chain's requests in stream order),
// one request admitted by apply_with itself (serial_one), and the refined receipt visibility.

template<uint32_t H>
TC_FN const auth::Receipt& opening_receipt(const auth::Receipt* candidate, uint32_t slot,
                                           const ReceiptLease* lease) {
#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
  // The candidate owns the covered consecutive slots starting at the opening
  // position. The parent still holds the complement, including across wrap.
  if (lease && lease->parent &&
      (slot + H - uint32_t(lease->opening % H)) % H >= lease->covered) return lease->parent[slot];
#endif
  return candidate[slot];
}

#if TC_CB_SPARSE_NONCE_CONFLICT && TC_CB_NONCE_PREFIX && TC_S5C_RECEIPT_SKIP
#if TC_CB_INDEX_RECEIPT_QUERIES
__device__ unsigned long long indexed_query_ranges, indexed_query_rows;
extern "C" __global__ void tc_live_indexed_query_stats(unsigned long long* out) {
  if (!blockIdx.x && !threadIdx.x) { out[0] = indexed_query_ranges; out[1] = indexed_query_rows; }
}
#endif
#if TC_CB_INDEX_QUERY_KEYS
// Hash the observed queries and stream the opening receipts across the grid.
// Receipt writers touch only a matching representative. A second matching
// physical slot sets MANY regardless of which writer won the first CAS.
template<class A>
TC_FN uint32_t query_bucket(A* a, uint32_t mask, uint32_t account, uint32_t root,
                            uint64_t session, uint64_t nonce, uint32_t insert) {
  uint32_t bucket = ring_hash(account, root, root ? 0 : session, nonce) & mask;
  for (;;) {
    const uint32_t prior = insert ? atomicCAS(&a->table[bucket], 0u, insert) : a->table[bucket];
    if (!prior) return insert;
    const uint32_t i = prior - 1;
    if (a->account[i] == account && ((a->flags[i] >> 1) & 1u) == root &&
        a->nonce[i] == nonce && (root || a->session[i] == session)) return prior;
    bucket = (bucket + 1) & mask;
  }
}

template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void intersect_receipt_queries(const auth::State<R,S,H>* state,
    Work<R,S,H>* a, uint32_t queries, uint32_t receipts, GridGroup grid, ReceiptLease* lease) {
  const uint32_t rank = grid.rank(), lanes = grid.size();
  const uint32_t capacity = 1u << (32 - __clz(2 * queries - 1));
  const uint32_t mask = capacity - 1;
  for (uint32_t i = rank; i < capacity; i += lanes) a->table[i] = 0;
  grid.sync();
  for (uint32_t j = rank; j < queries; j += lanes) {
    const uint32_t i = uint32_t(a->nonce_order[j]);
    const uint32_t owner = query_bucket(a, mask, a->account[i], (a->flags[i] >> 1) & 1u,
                                        a->session[i], a->nonce[i], i + 1);
    a->nonce_order[j] = (uint64_t(owner - 1) << 32) | i;
    a->ring[i] = 0;
  }
  grid.sync();
  for (uint32_t j = rank; j < receipts; j += lanes) {
    const auto& r = opening_receipt<H>(state->receipts, j, lease);
    if (r.root > 1) continue;
    const uint32_t owner = query_bucket(a, mask, r.account, r.root, r.session, r.nonce, 0);
    if (owner && atomicCAS(&a->ring[owner - 1], 0u, j + 1))
      atomicExch(&a->ring[owner - 1], MANY);
  }
  grid.sync();
  for (uint32_t j = rank; j < queries; j += lanes) {
    const uint64_t pair = a->nonce_order[j];
    const uint32_t i = uint32_t(pair), owner = uint32_t(pair >> 32);
    if (i != owner) a->ring[i] = a->ring[owner];
  }
}
#endif

// An authenticated nonce free at the opening cannot match an opening receipt
// (the S5c invariant). The ordered walker can still find its earlier use in
// this run. Scan just the few requests which might need the opening bank.
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ bool project_opening_receipts(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint64_t base, uint32_t receipt_count,
    GridGroup grid, ReceiptLease* lease) {
  using A = Work<R,S,H>;
  if (lease && !can_cover<H>(*lease, base, 0)) return false;
  const uint32_t rank = grid.rank(), lanes = grid.size(), nactive = a->active_chain_count;
  if (!rank) a->query_count = a->ordered_count = 0;
  for (uint32_t idx = rank; idx < nactive; idx += lanes) a->ordered_chain[a->active_chains[idx]] = 0;
  grid.sync();
  for (uint32_t i = begin + rank; i < end; i += lanes) {
    const uint32_t key = a->key[i];
    if (key >= A::CHAINS) continue;
    bool query, ordered;
    if (key < S) {
      const bool unavailable = auth::window_state(opening_nonce(*s, key), a->nonce[i]) != auth::NONCE_FREE;
      query = key < s->session_count && unavailable;
      ordered = unavailable || (a->flags[i] & 1);
    } else {
      const auto& cursor = s->roots[key - S];
      query = cursor.exhausted || a->nonce[i] < cursor.next;
      ordered = true;
    }
    if (ordered && !atomicExch(&a->ordered_chain[key], 1u)) atomicAdd(&a->ordered_count, 1u);
    if (query) {
      const uint32_t at = atomicAdd(&a->query_count, 1u);
      if (at < A::SPARSE_RECEIPT_QUERIES) a->receipt_queries[at] = i;
#if TC_CB_INDEX_RECEIPT_QUERIES
      // The earlier nonce classifier has joined. Reuse its sort space until
      // this lookup joins, before the next nonce pass can take ownership.
      a->nonce_order[at] = i;
#endif
    }
  }
  grid.sync();
  const uint32_t queries = a->query_count;
  if (queries > A::SPARSE_RECEIPT_QUERIES) {
#if TC_CB_INDEX_RECEIPT_QUERIES
#if TC_CB_INDEX_QUERY_KEYS
    intersect_receipt_queries(s, a, queries, receipt_count, grid, lease);
#else
    for (uint32_t j = rank; j < 2 * H; j += lanes) a->table[j] = 0;
    grid.sync();
    ring_build<true>(s, a, receipt_count, grid, lease);
    grid.sync();
    for (uint32_t j = rank; j < queries; j += lanes) {
      const uint32_t i = uint32_t(a->nonce_order[j]);
      a->ring[i] = ring_find<true>(s, a, a->account[i], (a->flags[i] >> 1) & 1u,
                                   a->session[i], a->nonce[i], lease);
    }
#endif
    if (!rank) { ++indexed_query_ranges; indexed_query_rows += queries; }
    grid.sync();
    return true;
#else
    return false;
#endif
  }
  if (!queries) return true;
  for (uint32_t slot = rank; slot < receipt_count; slot += lanes) {
    const auto& receipt = opening_receipt<H>(s->receipts, slot, lease);
    if (receipt.root > 1) continue;
    for (uint32_t q = 0; q < queries; ++q) {
      const uint32_t i = a->receipt_queries[q], root = (a->flags[i] >> 1) & 1u;
      if (receipt.account == a->account[i] && receipt.root == root && receipt.nonce == a->nonce[i] &&
          (root || receipt.session == a->session[i])) {
        // A second matching slot has the same meaning as indexed ring_find:
        // the existing conservative fallback resolves its exact visibility.
        if (atomicCAS(&a->ring[i], 0u, slot + 1)) atomicExch(&a->ring[i], MANY);
      }
    }
  }
  grid.sync();
  return true;
}
#endif

// B: one chain's requests in stream order (lane 0 of the warp; the warp finds them 32 at a time).
template<bool Refine = false, bool Indexed = false, uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void chain(const auth::State<R,S,H>* s, Work<R,S,H>* a, uint32_t c, uint32_t b,
                                          uint32_t first, uint32_t end, uint64_t base, const ReceiptLease* lease) {
  const uint32_t lane = threadIdx.x & 31;
  const bool rootc = c >= S;
  auth::NonceWindow win = {}; auth::Cursor cur = {};
  if (rootc) cur = s->roots[c - S];
  else if (c < s->session_count) win = s->sessions[c].nonce;
  const auth::NonceWindow opening = win;
  bool any = false;
  for (uint32_t from = b + (first - b) / 32 * 32; from < end; from += 32) {
    const uint32_t i0 = from + lane;
    unsigned bits = __ballot_sync(0xffffffffu, i0 < end && a->key[i0] == c);
    if (lane) continue;
    while (bits) {
#ifdef TC_ADMIT_BREAK_ORDER
      // Broken build (P3 prediction X1): a chain's requests taken latest first within 32.
      const unsigned l = 31 - __clz(bits); bits &= ~(1u << l);
#else
      const unsigned l = __ffs(bits) - 1; bits &= bits - 1;
#endif
      const uint32_t i = from + l; any = true;
      if constexpr (Refine) a->assume[i] = 0;
      const uint64_t n = a->nonce[i];
      auth::NonceState st = auth::NONCE_FREE;
      bool kept;
#if TC_S5C_RECEIPT_SKIP
      if (rootc) kept = cur.exhausted || n < cur.next;
      else { st = auth::window_state(win, n); kept = st != auth::NONCE_FREE; }
#else
      if (!rootc) st = auth::window_state(win, n);
      kept = true;
#endif
      bool found = false, same = false; uint32_t match = 0, adm = auth::APPLIED;
      if (kept) {
        // An event of this run that used this nonce: only if the nonce is no longer free here.
        uint32_t jw = 0xffffffffu;
        // An opening used or expired session nonce cannot become free during the run.
        const bool used_here = rootc ? (n < cur.next && n >= s->roots[c - S].next) :
            st != auth::NONCE_FREE &&
            (!TC_CB_REFINE_RECEIPT_VISIBILITY || auth::window_state(opening, n) == auth::NONCE_FREE);
        if (used_here) {
#if TC_CB_FIRST_NONCE_SOURCE
          if constexpr (Indexed) {
            // This mode is used only for immutable session chains. After
            // the first eligible occurrence, its nonce can never be free.
            const uint32_t first_use = a->first_nonce_event[i];
            if (first_use < i && a->adm[first_use] == auth::APPLIED) jw = first_use;
          } else
#endif
            for (uint32_t j = i; j-- > first;)
              if (a->key[j] == c && a->adm[j] == auth::APPLIED && a->nonce[j] == n) { jw = j; break; }
        }
        const uint32_t jr = a->ring[i];
        // Two entries the scan could meet first (their order is the positions'): the run goes in
        // order instead (this chain goes on with its results discarded).
        if (jr == MANY || (jr && jw != 0xffffffffu)) atomicOr(&a->fallback, FB_TWO);
        else if (jw != 0xffffffffu) { found = true; match = jw + 1; same = auth::equal(a->id[jw], a->id[i], 32); }
        else if (jr) {
          // Still in the ring if no event before this one took the position that reuses its slot:
          // assumed with every earlier request of the run applied; checked in C.
          const uint32_t prior = Refine ? a->k[i] : i - b;
          const bool there = slot_reused_at<H>(base, jr - 1) > base + prior;
          a->assume[i] = there ? 1 : 2;
          if (there) {
            found = true;
            match = FROM_RING | (jr - 1);
            same = auth::equal(opening_receipt<H>(s->receipts, jr - 1, lease).request, a->id[i], 32);
          }
        }
        if (found) adm = same ? auth::RETRY : auth::NONCE_CONFLICT;
      }
      if (!found) {
        if (rootc) {
          if (cur.exhausted) adm = auth::CORRUPT_STATE;
          else if (n < cur.next) adm = auth::ALREADY_EXECUTED;
          else if (n > cur.next) adm = auth::NONCE_GAP;
          else { adm = auth::APPLIED; auth::consume(cur); }
#ifdef TC_ADMIT_BREAK_MARK_REFUSED
          // Broken build (X3): the cursor moved for a refused request too.
          if (adm == auth::NONCE_GAP) auth::consume(cur);
#endif
        } else {
          if (a->flags[i] & 1) adm = auth::REVOKED_SESSION;
          else if (st == auth::NONCE_USED) adm = auth::ALREADY_EXECUTED;
          else if (st == auth::NONCE_DEAD) adm = auth::NONCE_EXPIRED;
          else { adm = auth::APPLIED; auth::window_use(win, n); }
#ifdef TC_ADMIT_BREAK_MARK_REFUSED
          // Broken build (X3): the nonce marked for a refused request too.
          if (adm == auth::REVOKED_SESSION) auth::window_use(win, n);
#endif
        }
      }
      a->adm[i] = adm; a->match[i] = match;
    }
  }
  if (!lane && any) {
    if (rootc) { a->top[c] = cur.next; a->used[c] = cur.exhausted; }
    else { a->top[c] = win.top; a->used[c] = win.used; }
    a->walked[c] = 1;
  }
}

// The execution walk owns separate result and admission arrays. Other callers
// keep their row-shaped outputs, including the zeroed per-event hash.
struct WalkOutputs {
  auth::Result* results;
  auth::Admission* admissions;
  uint32_t* stop;
  struct Row { auth::Result& result; auth::Admission& admission; };
  TC_FN Row operator[](uint32_t i) const { return {results[i], admissions[i]}; }
};
template<class Out>
TC_FN void finish_output(Out* rows, uint32_t i) {
  for (auto& byte : rows[i].hash) byte = 0;
}
TC_FN void finish_output(WalkOutputs rows, uint32_t i) {
  if (rows.admissions[i] == auth::CORRUPT_STATE || rows.admissions[i] == auth::CAPACITY_UNAVAILABLE)
    atomicOr(rows.stop, 1u);
}

// One request admitted by apply_with itself (a barrier, or a run that falls back), as the
// in-order loop does it.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN const auth::SessionTable* prepared_table(const Work<R,S,H>& work, const VerificationFact& fact, uint32_t i) {
#if TC_CB_LAZY_KEY_TABLES
  (void)work; (void)i;
  return fact.grant_table;
#else
  const uint32_t slot = work.prepared_grant[i];
  if (fact.grant_table) return fact.grant_table;
  return slot < Work<R,S,H>::GRANT_TABLES ? &work.grant_tables[slot] : nullptr;
#endif
}

template<bool Deferred,uint32_t R,uint32_t S,uint32_t H,typename Out,typename W>
static __device__ __noinline__ void serial_one(auth::State<R,S,H>* s, const auth::Genesis<R>* genesis, const auth::Request* requests,
    uint32_t i, Out outputs, W* w, const VerificationFact* facts, auth::Scratch* scratch,
    bool grant_barrier = false) {
  w->admit.scalar_admission = 1;  // apply_with can change the market and its kept trees directly.
  auto&& out = outputs[i]; FactVerification fact{facts[i]}; DeferredExecution<W> execution{*w, i};
  const auto* grant_table = prepared_table(w->admit, facts[i], i);
  out.admission = auth::apply_with(*s, *genesis, requests[i].bytes, requests[i].length,
                                  out.result, scratch[0], fact, execution, grant_table,
                                  grant_barrier ? &w->admit.grant_destination : nullptr);
  if (grant_barrier) {
    w->admit.grant_source = grant_table;
    if (out.admission != auth::APPLIED) w->admit.grant_destination = S;
    // A GRANT_KEYED installs a session too (its session directory is rebuilt below as a GRANT's).
    w->admit.grant_changed = out.admission == auth::APPLIED && auth::grant_kind(out.result.kind) && !out.result.control;
  }
  ++w->applications;
  if constexpr (Deferred) { out.error = 0; w->event_positions[i] = s->market.executed; w->event_trades[i] = w->trade_count; }
  else finish_output(outputs, i);
}

#if defined(TC_ADMIT_DIAG) && TC_ADMIT_DIAG
#define TC_ADMIT_SPAN(k) do{if(!grid.rank()){const unsigned long long n_=diag_now();a->spans[k]+=n_-t_;t_=n_;}}while(0)
#else
#define TC_ADMIT_SPAN(k) do{}while(0)
#endif

template<bool CountNonceEvents = true, uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ void scan_admitted(Work<R,S,H>* a, uint32_t begin, uint32_t end,
                                                 uint64_t base, bool direct);

#if TC_CB_REFINE_RECEIPT_VISIBILITY
struct ReceiptVisibilityStats { unsigned long long eligible, converged, exact_fallback; };
static __device__ ReceiptVisibilityStats receipt_visibility_stats;

template<uint32_t R,uint32_t S,uint32_t H>
static __device__ __noinline__ void refine_receipt_visibility(const auth::State<R,S,H>* s,
    Work<R,S,H>* a, uint32_t begin, uint32_t end, uint32_t chains, uint64_t base,
    GridGroup grid, const ReceiptLease* lease) {
  const auto* failure = reinterpret_cast<volatile uint32_t*>(&a->fallback);
  uint32_t observed = *failure;
  if (observed != FB_ASSUMED) return;
  if (!grid.rank()) atomicAdd(&receipt_visibility_stats.eligible, 1ull);
  for (uint32_t pass = 0; pass < 2 && observed == FB_ASSUMED; ++pass) {
    // All CTAs must read the same flag before the owner clears it.
    grid.sync();
    if (!grid.rank()) a->fallback = 0;
    grid.sync();
    const uint32_t nactive = a->active_chain_count;
    for (uint32_t idx = grid.rank() / 32; idx < nactive; idx += grid.size() / 32) {
      const uint32_t c = a->active_chains[idx];
      if (c >= chains) continue;
      const uint32_t first = a->chain_first[c], last = a->chain_end[c];
      if (first < last) chain<true>(s, a, c, begin, first, last, base, lease);
    }
    grid.sync();
    // Recheck every opening receipt lookup against the new candidate's apply prefix.
    scan_admitted<false>(a, begin, end, base, false);
    grid.sync();
    observed = *failure;
  }
  if (!grid.rank()) {
    if (observed) atomicAdd(&receipt_visibility_stats.exact_fallback, 1ull);
    else atomicAdd(&receipt_visibility_stats.converged, 1ull);
  }
}
#endif

