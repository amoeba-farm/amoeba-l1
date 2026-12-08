// Request intake: checking requests and pooling them (add_request, intake_request, intake_key,
// intake_flush), with the intake-lane switches.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// A request is one packet (the largest is under one fragment), so the frame
// that completes it is the frame that carried it: its ring slot is one number.
static_assert(16+32+4+4 + 4 + auth::MAX_REQUEST_BYTES <= transport::FRAGMENT_BYTES, "a request fits one frame");
// Check a request and pool it. `sequence`: the ring position of the frame that
// brought it. `passed`: a key that the grid's lanes found this exact request's
// signature valid under (intake_flush), or null; where a candidate key equals
// it, that key's check is not made again. Every other check is the same.
#if TC_S5C_DIAG_VERIFY
// S5c diagnostic (device globals: no layout change), per validator identity:
// 0 pool_request calls, 1 trades, 2 trades with a key the lanes passed, 3
// session-key ed25519 checks on the lane, 4 pooled-grant ed25519 checks on the
// lane, 5 Falcon checks on the lane, 6 full-intake pools (no lanes), 7 lane
// answers not used (fallback); cycles of 3+4 and of 5. Read by
// tc_s5c_verify_counts.
__device__ unsigned long long tc_verify_counts[8][8], tc_verify_cycles[8][2];
TC_FN void verify_count(uint32_t who, uint32_t k) { if (who < 8 && k < 8) atomicAdd(&tc_verify_counts[who][k], 1ull); }
static __device__ __noinline__ bool counted_ed_verify(uint32_t who, uint32_t k, const uint8_t* key, const uint8_t* m, uint32_t ml,
                                                      const uint8_t* sig, uint32_t sl, crypto::ed25519::VerifyScratch& s) {
  const long long t = clock64(); verify_count(who, k);
  const bool ok = crypto::ed25519::verify_valid_key(key, 32, m, ml, sig, sl, s);
  if (who < 8) atomicAdd(&tc_verify_cycles[who][0], (unsigned long long)(clock64() - t));
  return ok;
}
#endif
#if defined(TC_LANE_POOL_ID) && TC_LANE_POOL_ID
#if !(defined(TC_SHA_WORDS) && TC_SHA_WORDS)
#error "TC_LANE_POOL_ID uses sha_domain_words (TC_SHA_WORDS)"
#endif
// request_identity for a request pool_request has already parsed (`parsed`
// is auth::parse of these bytes): the same hash without parsing again, read a word at a time.
// An import row (settlement) takes request_identity's own path.
TC_FN bool pool_identity(const auth::Request& request, const auth::Parsed& parsed, uint8_t id[32]) {
#if TC_SETTLEMENT
  if (settle::is_import(request.bytes, request.length)) return request_identity(request, id);
#endif
  const uint8_t domain[32] = "amoeba/tensor/request/v1";
  sha_domain_words(domain, request.bytes, parsed.signed_len, id);
  return true;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
#if TC_S5C_INTAKE_LANES
static __device__ __noinline__ bool pool_request(Actor<R,S,H,B,N,Bytes>& a, const auth::Request& request,
                                                 uint64_t sequence, const uint8_t* passed, const uint8_t* id_pre = nullptr
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
                                                 , const uint8_t* leaf_pre = nullptr
#endif
                                                 ) {
#else
static __device__ __noinline__ bool pool_request(Actor<R,S,H,B,N,Bytes>& a, const auth::Request& request,
                                                 uint64_t sequence, const uint8_t* passed) {
#endif
  TC_ROUND_SPAN(CHECKING); // diagnostic only (runtime/round_trace.cuh)
#if TC_S5C_DIAG_CHECKS
  TC_CHECK_SITE(0);
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(30, 0); ::tc::lane::lap_start();
#endif
#if TC_S5C_DIAG_VERIFY
  verify_count(a.link.identity, 0);
#endif
  auth::Parsed parsed;
  if (!auth::parse(request.bytes, request.length, parsed) || !equal(request.bytes+32, auth::signing_chain(a.genesis.id), 32) ||
      parsed.market != a.replica.stable.safety.market || parsed.account >= R) return false;
#if TC_INDEXED_ADMISSION
  // The scans below visit only the positions the index cannot rule out, in
  // the same order, with the same bodies (admission_index.cuh).
  admit_index::Index* pool_index = admit_index::ready(a);
  const uint64_t request_hash = pool_index ? admit_index::bytes_hash(request) : 0;
  for (unsigned i = admit_index::copy_from(pool_index, request, request_hash, 0); i < a.request_count;
       i = admit_index::copy_from(pool_index, request, request_hash, i + 1)) {
    auto& old = a.requests[i];
    if (old.length == request.length && equal(old.bytes, request.bytes, request.length)) return true;
  }
#else
  for (unsigned i = 0; i < a.request_count; ++i) {
    auto& old = a.requests[i];
    if (old.length == request.length && equal(old.bytes, request.bytes, request.length)) return true;
  }
#endif
  // A request that has already run in the committed history, or never can,
  // is not held again: a retransmission after finality must not refill the pool.
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(33);
#endif
  auto committed = find(a.replica.history, a.replica.stable.safety.committed);
  if (committed < B && auth::spent(TC_CB_STATE(a, a.replica.history.entries[committed].execution), parsed)) return true;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(35);
#endif
  // Pool admission (docs/keys-and-identity.md): a session's
  // nonce is admitted once; another request already pooled with the same
  // session and nonce refuses it (the first to arrive keeps its place).
  // Inside the window and unused in the committed state is checked just above
  // (spent). Advisory: execution decides, in stream order.
#if TC_MAKER_SLOTS
  if (auth::session_kind(parsed.kind)) {
#else
  if (parsed.kind == auth::TRADE) {
#endif
    auth::Parsed other;
#if TC_INDEXED_ADMISSION
    for (unsigned i = admit_index::session_from(pool_index, parsed.account, parsed.session, parsed.nonce, 0); i < a.request_count;
         i = admit_index::session_from(pool_index, parsed.account, parsed.session, parsed.nonce, i + 1))
#else
    for (unsigned i = 0; i < a.request_count; ++i)
#endif
#if TC_MAKER_SLOTS
      if (auth::parse(a.requests[i].bytes, a.requests[i].length, other) && auth::session_kind(other.kind) &&
#else
      if (auth::parse(a.requests[i].bytes, a.requests[i].length, other) && other.kind == auth::TRADE &&
#endif
          other.account == parsed.account && other.session == parsed.session && other.nonce == parsed.nonce) {
        ++a.admission_refusals; return false;
      }
  }
  // A root request (grant, revocation) is admitted only if its nonce is next
  // for its account: after the committed cursor and every pooled root request
  // of that account, and not held by another pooled request
  // (docs/keys-and-identity.md; a reversible
  // choice). Root nonces stay consecutive, so a
  // root request with a gap could not run; pooled, it would wait, and the pass
  // would choose an order. Refused, it takes no position; its sender resends it
  // after its predecessor. A grant with no free session slot is admitted: it
  // runs, to a rejection (NO_FREE_SLOT).
#if TC_MAKER_SLOTS
  if (!auth::session_kind(parsed.kind) && committed < B) {
#else
  if (parsed.kind != auth::TRADE && committed < B) {
#endif
    uint64_t next = TC_CB_STATE(a, a.replica.history.entries[committed].execution).roots[parsed.account].next;
    auth::Parsed other;
    for (bool moved = true; moved;) {
      moved = false;
#if TC_INDEXED_ADMISSION
      for (unsigned i = admit_index::root_from(pool_index, parsed.account, next, false, 0); i < a.request_count;
           i = admit_index::root_from(pool_index, parsed.account, next, false, i + 1))
#else
      for (unsigned i = 0; i < a.request_count; ++i)
#endif
#if TC_MAKER_SLOTS
        if (auth::parse(a.requests[i].bytes, a.requests[i].length, other) && !auth::session_kind(other.kind) &&
#else
        if (auth::parse(a.requests[i].bytes, a.requests[i].length, other) && other.kind != auth::TRADE &&
#endif
            other.account == parsed.account && other.nonce == next) { ++next; moved = true; }
    }
    if (parsed.nonce != next) { ++a.admission_refusals; return false; }
  }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(37);
#endif
  // Verify cryptographic provenance before reserving pending-request memory.
  // This does NOT activate a grant or consume a nonce. Ordered auth::apply still
  // checks authority/revocation against the selected branch before execution.
#if TC_MAKER_SLOTS
  if (!auth::session_kind(parsed.kind)) {
#else
  if (parsed.kind != auth::TRADE) {
#endif
#if TC_S5C_DIAG_VERIFY
    { const long long t0 = clock64(); verify_count(a.link.identity, 5);
      const bool bad = parsed.signature[1] || !crypto::falcon::verify(a.genesis.keys[parsed.account],897,
        request.bytes,parsed.signed_len,parsed.signature,parsed.signature_len,a.scratch.auth.falcon);
      if (a.link.identity < 8) atomicAdd(&tc_verify_cycles[a.link.identity][1], (unsigned long long)(clock64() - t0));
      if (bad) return false; }
#else
    if (parsed.signature[1] || !crypto::falcon::verify(a.genesis.keys[parsed.account],897,
        request.bytes,parsed.signed_len,parsed.signature,parsed.signature_len,a.scratch.auth.falcon)) return false;
#endif
    if (parsed.kind == auth::GRANT && !crypto::ed25519::public_key_valid(parsed.body,a.scratch.auth.ed)) return false;
    // GRANT_KEYED (docs/keys-and-identity.md): an Ed25519 key must be valid; a scheme apply_with would refuse
    // (SCHEME_REFUSED) is kept out too. A Falcon key's parts are checked by ordered admission (KEY_INCOMPLETE).
    if (parsed.kind == auth::GRANT_KEYED &&
        ((parsed.body[0] != auth::SCHEME_ED25519 && parsed.body[0] != auth::SCHEME_FALCON) ||
         (parsed.body[0] == auth::SCHEME_ED25519 && !crypto::ed25519::public_key_valid(parsed.body + 32,a.scratch.auth.ed))))
      return false;
  } else {
    bool authenticated = false;
#if TC_S5C_DIAG_VERIFY
    verify_count(a.link.identity, 1); if (passed) verify_count(a.link.identity, 2);
#endif
    for (unsigned n=0;n<TC_CB_COUNT(a.replica.history.count) && !authenticated;++n) {
      const auto& execution=TC_CB_STATE(a, a.replica.history.entries[n].execution);
      for (unsigned i=0;i<execution.session_count;++i) {
        auto& session=execution.sessions[i];
        if (session.account==parsed.account && session.id==parsed.session && !auth::session_ed25519(session)) {
          // A Falcon session (auth.cuh session_falcon): its own scheme's check, never the Ed25519 one or a lane's.
          if (auth::session_signature_valid(session,i,request.bytes,parsed,a.scratch.auth)) { authenticated=true; break; }
          continue;
        }
        if (session.account==parsed.account && session.id==parsed.session &&
            ((passed && equal(passed,session.key,32)) ||
#if TC_S5C_DIAG_VERIFY
             counted_ed_verify(a.link.identity,3,session.key,request.bytes,parsed.signed_len,parsed.signature,parsed.signature_len,a.scratch.auth.ed)
#else
             crypto::ed25519::verify_valid_key(session.key,32,request.bytes,parsed.signed_len,
                                    parsed.signature,parsed.signature_len,a.scratch.auth.ed)
#endif
             )) { authenticated=true; break; }
      }
    }
    auth::Parsed grant;
#if TC_INDEXED_ADMISSION
    for (unsigned i=admit_index::root_from(pool_index,parsed.account,parsed.session,true,0);i<a.request_count && !authenticated;
         i=admit_index::root_from(pool_index,parsed.account,parsed.session,true,i+1))
#else
    for (unsigned i=0;i<a.request_count && !authenticated;++i)
#endif
      if (auth::parse(a.requests[i].bytes,a.requests[i].length,grant) && grant.kind==auth::GRANT &&
          grant.account==parsed.account && grant.nonce==parsed.session &&
          ((passed && equal(passed,grant.body,32)) ||
#if TC_S5C_DIAG_VERIFY
           counted_ed_verify(a.link.identity,4,grant.body,request.bytes,parsed.signed_len,parsed.signature,parsed.signature_len,a.scratch.auth.ed)
#else
           crypto::ed25519::verify_valid_key(grant.body,32,request.bytes,parsed.signed_len,
                                  parsed.signature,parsed.signature_len,a.scratch.auth.ed)
#endif
           )) authenticated=true;
    // A request arriving before its grant is retransmitted after the grant
    // arrives. An unknown key is never treated as authenticated by default.
    if (!authenticated) return false;
  }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  ::tc::lane::lap(39);
#endif
  if (a.request_count == a.POOL) { ++a.resource_deferrals; return false; }
  // Held from here on: it joins the arrival log at the ring position of the
  // frame that brought it (the message being handled is the link's ready one).
  uint8_t id[32];
#if TC_S5C_INTAKE_LANES
  // S5c: the identity the lanes computed for this request, else here.
  if (id_pre) copy32(id, id_pre);
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
  if ((!id_pre && !request_identity(request, id)) || !arrival_append(a.arrivals, a.request_count, sequence, id, id_pre ? leaf_pre : nullptr)) {
#else
  if ((!id_pre && !request_identity(request, id)) || !arrival_append(a.arrivals, a.request_count, sequence, id)) {
#endif
    a.error = ACTOR_STATE; return false;
  }
#elif defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { ::tc::lane::lap(39);
#if defined(TC_LANE_POOL_ID) && TC_LANE_POOL_ID
    const bool idok = pool_identity(request, parsed, id);
#else
    const bool idok = request_identity(request, id);
#endif
    ::tc::lane::lap(59);
    const bool apok = idok && arrival_append(a.arrivals, a.request_count, sequence, id); ::tc::lane::lap(61);
    if (!apok) { a.error = ACTOR_STATE; return false; } }
#elif defined(TC_LANE_POOL_ID) && TC_LANE_POOL_ID
  if (!pool_identity(request, parsed, id) || !arrival_append(a.arrivals, a.request_count, sequence, id)) {
    a.error = ACTOR_STATE; return false;
  }
#else
  if (!request_identity(request, id) || !arrival_append(a.arrivals, a.request_count, sequence, id)) {
    a.error = ACTOR_STATE; return false;
  }
#endif
#if TC_INDEXED_ADMISSION
  admit_index::added(a, pool_index, request, request_hash);
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  a.requests[a.request_count++] = request; ::tc::lane::lap(63); return true;
#else
  a.requests[a.request_count++] = request; return true;
#endif
}
// A request the link has ready, checked and pooled at once on this lane.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool add_request(Actor<R,S,H,B,N,Bytes>& a, const auth::Request& request) {
  return pool_request(a, request, a.link.ready_sequence, nullptr);
}
// Batched intake, the runtime's. A
// request a turn takes in is held, with its sender and ring position, until
// the turn's drive: intake_flush then checks all of them side by side on the
// grid and pools each, in the order they came, by pool_request. Nothing reads
// the pool between the two (a turn's other messages never do), so what is
// pooled, rejected or deferred, in what order and with what arrival entry, is
// what add_request decided one at a time. A rejection is counted when it is
// known, at the flush. Storage for H requests; a turn takes in far fewer, and
// a full intake is pooled first (with the lane's scalar checks), so the order
// holds and nothing is refused for room.
#if TC_S5C_REQUEST_SEEN
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void seen_clear(Actor<R,S,H,B,N,Bytes>& a) {
  for (uint32_t i = 0; i < a.SEEN; ++i) for (uint32_t k = 0; k < 8; ++k) a.seen_ids[i][k] = 0;
  a.seen_count = 0; ++a.seen_clears;
}
TC_FN bool seen_empty(const uint8_t* x) { for (uint32_t k = 0; k < 8; ++k) if (x[k]) return false; return true; }
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool seen_has(const Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  for (uint32_t i = auth::read32(id) & (a.SEEN - 1), n = 0; n < a.SEEN; ++n, i = (i + 1) & (a.SEEN - 1)) {
    if (seen_empty(a.seen_ids[i])) return false;
    if (equal(a.seen_ids[i], id, 32)) return true;
  }
  return false;
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ void seen_put(Actor<R,S,H,B,N,Bytes>& a, const uint8_t id[32]) {
  static_assert((Actor<R,S,H,B,N,Bytes>::SEEN & (Actor<R,S,H,B,N,Bytes>::SEEN - 1)) == 0, "a power of two");
  if (seen_empty(id)) return;
  if (2 * (a.seen_count + 1) > a.SEEN) seen_clear(a);
  for (uint32_t i = auth::read32(id) & (a.SEEN - 1), n = 0; n < a.SEEN; ++n, i = (i + 1) & (a.SEEN - 1)) {
    if (equal(a.seen_ids[i], id, 32)) return;
    if (seen_empty(a.seen_ids[i])) { copy32(a.seen_ids[i], id); ++a.seen_count; return; }
  }
}
// The ready message's transport id when it is a whole message (not a bundle's part).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN const uint8_t* ready_message_id(const Actor<R,S,H,B,N,Bytes>& a) {
  const auto& e = a.link;
  if (e.part_offset || e.ready_peer >= N+1) return nullptr;
  return e.incoming[e.ready_peer][e.ready_slot].assembly.id;
}
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool intake_request(Actor<R,S,H,B,N,Bytes>& a, const auth::Request& request, uint32_t source) {
  if (a.intake_count == H) {
#if TC_S5C_DIAG_VERIFY
    verify_count(a.link.identity, 6);
#endif
    for (unsigned i = 0; i < a.intake_count && !a.error; ++i) {
      auto& in = a.intake[i];
      if (!pool_request(a, in.request, in.sequence, nullptr)) {
        --a.accepted_messages; ++a.rejected_messages; ++a.source_rejections[in.source < N+1 ? in.source : N];
      }
#if TC_S5C_REQUEST_SEEN
      else if (in.has_id) seen_put(a, in.msg_id);
#endif
    }
    a.intake_count = 0;
  }
  auto& in = a.intake[a.intake_count++];
  in.request = request; in.source = source; in.sequence = a.link.ready_sequence;
#if TC_S5C_REQUEST_SEEN
  { const uint8_t* id = ready_message_id(a); in.has_id = id ? 1u : 0u; if (id) copy32(in.msg_id, id); }
#endif
  return true;
}
// The key pool_request would check a trade's signature with first: the
// session's in the first history node that has it (and its prepared table),
// else the first pooled grant of that session, else the first grant of it
// taken in earlier this turn (pooled by then, if it is pooled at all). Null
// for anything else, or where pool_request would answer before any key: a
// request it would refuse unread, a copy of one pooled or taken in earlier, or
// one already spent in the committed state. Only a hint: pool_request checks
// whatever it does not find passed for exactly that key.
#if defined(TC_LANE_INTAKE_HASH) && TC_LANE_INTAKE_HASH
#if !TC_INDEXED_ADMISSION
#error "TC_LANE_INTAKE_HASH uses admit_index::bytes_hash"
#endif
constexpr uint32_t INTAKE_HASHES = 4096;
#if !TC_CB_SLIM_LIVE_SINK
__device__ uint64_t tc_intake_hash[8][INTAKE_HASHES];  // [validator identity][intake index], this flush's
#endif
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ const uint8_t* intake_key(const Actor<R,S,H,B,N,Bytes>& a, uint32_t index,
                                                        auth::Parsed& parsed, const auth::SessionTable*& table) {
  table = nullptr;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(73, 0);
#endif
  const auto& request = a.intake[index].request;
#if defined(TC_LANE_INTAKE_HASH) && TC_LANE_INTAKE_HASH
  // Each intake request's byte hash, kept for the turn's later requests'
  // copy check below (a copy has the same hash; a different hash cannot be a copy).
  const bool hashed = a.link.identity < 8 && index < INTAKE_HASHES;
  const uint64_t own_hash = admit_index::bytes_hash(request);
  if (hashed) tc_intake_hash[a.link.identity][index] = own_hash;
#endif
  if (!auth::parse(request.bytes, request.length, parsed) || !equal(request.bytes+32, auth::signing_chain(a.genesis.id), 32) ||
#if TC_MAKER_SLOTS
      parsed.market != a.replica.stable.safety.market || parsed.account >= R || !auth::session_kind(parsed.kind)) return nullptr;
#else
      parsed.market != a.replica.stable.safety.market || parsed.account >= R || parsed.kind != auth::TRADE) return nullptr;
#endif
#if TC_INDEXED_ADMISSION
  const admit_index::Index* pool_index = admit_index::peek(a);
  const uint64_t request_hash = pool_index ? admit_index::bytes_hash(request) : 0;
  for (unsigned i = admit_index::copy_from(pool_index, request, request_hash, 0); i < a.request_count;
       i = admit_index::copy_from(pool_index, request, request_hash, i + 1))
#else
  for (unsigned i = 0; i < a.request_count; ++i)
#endif
    if (a.requests[i].length == request.length && equal(a.requests[i].bytes, request.bytes, request.length)) return nullptr;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  { TC_LANE_T(76, 0);
#endif
#if defined(TC_LANE_INTAKE_HASH) && TC_LANE_INTAKE_HASH
  for (unsigned i = 0; i < index; ++i)
    if ((!hashed || tc_intake_hash[a.link.identity][i] == own_hash) &&
        a.intake[i].request.length == request.length && equal(a.intake[i].request.bytes, request.bytes, request.length)) return nullptr;
#else
  for (unsigned i = 0; i < index; ++i)
    if (a.intake[i].request.length == request.length && equal(a.intake[i].request.bytes, request.bytes, request.length)) return nullptr;
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  }
#endif
  auto committed = find(a.replica.history, a.replica.stable.safety.committed);
  if (committed < B && auth::spent(TC_CB_STATE(a, a.replica.history.entries[committed].execution), parsed)) return nullptr;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(79, 0);
#endif
  for (unsigned n = 0; n < TC_CB_COUNT(a.replica.history.count); ++n) {
    const auto& execution = TC_CB_STATE(a, a.replica.history.entries[n].execution);
    for (unsigned i = 0; i < execution.session_count; ++i) {
      const auto& session = execution.sessions[i];
      if (session.account == parsed.account && session.id == parsed.session) {
        // A lane checks Ed25519 only: a Falcon session's request, or a signature that is not 64 bytes, gets none
        // (pool_request checks it by its session's scheme).
        if (!auth::session_ed25519(session) || parsed.signature_len != 64) return nullptr;
        table = &session.table; return session.key;
      }
    }
  }
  auth::Parsed grant;
#if TC_INDEXED_ADMISSION
  for (unsigned i = admit_index::root_from(pool_index, parsed.account, parsed.session, true, 0); i < a.request_count;
       i = admit_index::root_from(pool_index, parsed.account, parsed.session, true, i + 1))
#else
  for (unsigned i = 0; i < a.request_count; ++i)
#endif
    if (auth::parse(a.requests[i].bytes, a.requests[i].length, grant) && grant.kind == auth::GRANT &&
        grant.account == parsed.account && grant.nonce == parsed.session) return grant.body;
  for (unsigned i = 0; i < index; ++i)
    if (auth::parse(a.intake[i].request.bytes, a.intake[i].request.length, grant) && grant.kind == auth::GRANT &&
        grant.account == parsed.account && grant.nonce == parsed.session) return grant.body;
  return nullptr;
}
// The turn's intake: list a lane for every trade with a key to check and queue
// them (false: the turn waits for the grid, then calls this again); once they
// are done, pool every request in order. `Checks` gives the lanes
// (parallel/request_checks.cuh) and queues them.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Checks>
static __device__ __noinline__ bool intake_flush(Actor<R,S,H,B,N,Bytes>& a, const Checks& checks) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(INTAKE);
#endif
  auto& j = checks.checks();
  if (!a.intake_count) return true;
  if (j.phase == j.EMPTY) {
#if TC_INDEXED_ADMISSION
    admit_index::ready(a); // intake_key reads it (admit_index::peek)
#endif
    j.count = 0; j.owner = &a; auth::Parsed parsed; const auth::SessionTable* table;
    for (unsigned i = 0; i < a.intake_count; ++i) {
      const uint8_t* key = intake_key(a, i, parsed, table);
      if (!key) continue;
      auto& l = j.lanes[j.count++];
      l.table = table; l.message = a.intake[i].request.bytes; l.message_len = parsed.signed_len;
      l.signature = parsed.signature; l.signature_len = parsed.signature_len; l.index = i; l.ok = 0;
      copy32(l.key, key);
    }
#if TC_S5C_INTAKE_LANES
    j.intake_base = reinterpret_cast<const uint8_t*>(&a.intake[0].request);
    j.intake_stride = sizeof(a.intake[0]); j.intake_count = a.intake_count;
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
    j.intake_seq_offset = uint32_t(reinterpret_cast<const uint8_t*>(&a.intake[0].sequence) - reinterpret_cast<const uint8_t*>(&a.intake[0].request));
#endif
    if (j.count || j.intake_count) {
#else
    if (j.count) {
#endif
      if (!checks.queue_checks()) a.error = ACTOR_STATE;
      return false;
    }
  } else if (j.phase == j.READY) {
    j.phase = j.EMPTY;
#if TC_S5C_INTAKE_LANES
    if (j.owner != &a) { j.count = 0; j.intake_count = 0; } // answers for another actor: none used
#else
    if (j.owner != &a) j.count = 0; // answers for another actor: none used
#endif
  } else { a.error = ACTOR_STATE; return true; }
#if TC_S5C_INTAKE_LINEAR
  // S5c: the lanes were listed in intake order (one at most a request), so
  // each request's lane is found by one cursor moving forward: O(intake +
  // lanes) a flush, where the scans below are O(intake x lanes). Same lane,
  // same answer, same fallback count.
  for (unsigned i = 0, k = 0; i < a.intake_count && !a.error; ++i) {
    auto& in = a.intake[i]; const uint8_t* passed = nullptr;
    while (k < j.count && j.lanes[k].index < i) ++k;
    const bool has_lane = k < j.count && j.lanes[k].index == i;
    if (has_lane && j.lanes[k].ok) passed = j.lanes[k].key;
    else if (has_lane) { ++j.fallback;
#if TC_S5C_DIAG_VERIFY
      verify_count(a.link.identity, 7);
#endif
    }
#if TC_S5C_INTAKE_LANES
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
    if (!pool_request(a, in.request, in.sequence, passed, i < j.intake_count && j.ids_ok[i] ? j.ids[i] : nullptr, i < j.intake_count && j.ids_ok[i] ? j.leaves[i] : nullptr)) {
#else
    if (!pool_request(a, in.request, in.sequence, passed, i < j.intake_count && j.ids_ok[i] ? j.ids[i] : nullptr)) {
#endif
#else
    if (!pool_request(a, in.request, in.sequence, passed)) {
#endif
      --a.accepted_messages; ++a.rejected_messages; ++a.source_rejections[in.source < N+1 ? in.source : N];
    }
#if TC_S5C_REQUEST_SEEN
    else if (in.has_id) seen_put(a, in.msg_id);
#endif
  }
#if TC_S5C_INTAKE_LANES
  j.intake_count = 0;
#endif
  a.intake_count = 0; j.count = 0;
  return true;
#endif
  for (unsigned i = 0; i < a.intake_count && !a.error; ++i) {
    auto& in = a.intake[i]; const uint8_t* passed = nullptr;
    for (unsigned k = 0; k < j.count; ++k) if (j.lanes[k].index == i && j.lanes[k].ok) { passed = j.lanes[k].key; break; }
#if TC_S5C_DIAG_VERIFY
    if (!passed) for (unsigned k = 0; k < j.count; ++k) if (j.lanes[k].index == i) { ++j.fallback; verify_count(a.link.identity, 7); break; }
#else
    if (!passed) for (unsigned k = 0; k < j.count; ++k) if (j.lanes[k].index == i) { ++j.fallback; break; }
#endif
#if TC_S5C_INTAKE_LANES
#if defined(TC_LANE_INTAKE_LEAF) && TC_LANE_INTAKE_LEAF
    if (!pool_request(a, in.request, in.sequence, passed, i < j.intake_count && j.ids_ok[i] ? j.ids[i] : nullptr, i < j.intake_count && j.ids_ok[i] ? j.leaves[i] : nullptr)) {
#else
    if (!pool_request(a, in.request, in.sequence, passed, i < j.intake_count && j.ids_ok[i] ? j.ids[i] : nullptr)) {
#endif
#else
    if (!pool_request(a, in.request, in.sequence, passed)) {
#endif
      --a.accepted_messages; ++a.rejected_messages; ++a.source_rejections[in.source < N+1 ? in.source : N];
    }
#if TC_S5C_REQUEST_SEEN
    else if (in.has_id) seen_put(a, in.msg_id);
#endif
  }
#if TC_S5C_INTAKE_LANES
  j.intake_count = 0;
#endif
  a.intake_count = 0; j.count = 0;
  return true;
}
