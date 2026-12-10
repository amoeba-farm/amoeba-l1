// Part of auth.cuh, included only from there (inside namespace tc::auth).
// The ordered admission itself (apply_with), apply, and the pool's questions (spent, ready).

// Verification facts and deferred private replay may specialize these two
// operations. All ordered admission, retry and nonce rules stay in this body.
template<uint32_t R, uint32_t S, uint32_t H,typename Verification,typename Execution>
static __device__ __noinline__ Admission apply_with(State<R,S,H>& s, const Genesis<R>& genesis,
                                              const uint8_t* bytes, uint32_t length,
                                              Result& result, Scratch& scratch,
                                              Verification& verification,Execution& execution) {
  result = {};
#if TC_SETTLEMENT && TC_FORMAT_B
  settle_rebase(s);
#endif
#if TC_SETTLEMENT
  if (settle::is_import(bytes, length)) return apply_import(s, genesis, bytes, length, result, scratch);
#endif
#if TC_LIST_STREAM
  if (s.market.market == settle::LIST_STREAM) return WRONG_MARKET;  // no book: list rows only (section 8.1)
#endif
  auto& p = scratch.parsed;
  if (!parse(bytes, length, p)) return MALFORMED;
  if (!equal(bytes+32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;
  if (p.market != s.market.market) return WRONG_MARKET;
  if (p.account >= R) return UNKNOWN_ACCOUNT;
  if (!consistent(s)) return CORRUPT_STATE;
  // Root pairs and root changes are the execution tree's: this tree keeps no KEY
  // parts, no backup contexts and no changed keys (its apply_with is not instantiated by the production ordering cubin).
  if (p.kind == SLH_PART || p.kind == ROOT_CHANGE || p.kind == OPEN_PAIR) return KEY_INCOMPLETE;
#if TC_WORM_VM
  // Worm VM v2 (19-23) is the execution tree's too (worm/worm_vm_auth.cuh); its else-branch below would revoke.
  if (worm_vm_kind(p.kind)) return KEY_INCOMPLETE;
#endif
#if TC_MAKER_SLOTS
  const bool root = !session_kind(p.kind);
#else
  const bool root = p.kind != TRADE;
#endif
  uint32_t session = S;
  for (uint32_t i = 0; i < s.session_count; ++i)
    if (s.sessions[i].account == p.account && s.sessions[i].id == p.session) { session = i; break; }
  if (root) {
    if (!verification.verify(true,genesis.keys[p.account],bytes,length,p,scratch)) return BAD_SIGNATURE;
  } else {
    if (session == S) return UNKNOWN_SESSION;
    if (!session_ed25519(s.sessions[session])) return CORRUPT_STATE;  // never installed here (see Session)
    // An Ed25519 session signs with exactly 64 bytes (a TRADE may carry up to 713 since the Falcon sessions).
    if (p.signature_len != 64) return BAD_SIGNATURE;
    if (!verification.verify(false,s.sessions[session].key,bytes,length,p,scratch,&s.sessions[session].table)) return BAD_SIGNATURE;
  }
  uint8_t id[32]; Sha256 hash;
  const uint8_t request_domain[32] = "amoeba/tensor/request/v1";
#if defined(TC_SHA_WORDS) && TC_SHA_WORDS
  // P4.3: the same 32 bytes, the message read a word at a time (tc.cuh sha_domain_words).
  (void)hash; sha_domain_words(request_domain, bytes, p.signed_len, id);
#else
  sha_init(&hash); sha_update(&hash, request_domain, 32); sha_update(&hash, bytes, p.signed_len); sha_final(&hash, id);
#endif
  // Authentication precedes retries. A revoked session may retrieve a receipt
  // still kept here, but its old signature never executes anything again.
#if TC_S5C_RECEIPT_SKIP
  // S5c: a receipt of this key is kept only for a nonce this state has used
  // (apply writes the receipt and uses the nonce together; prefix.cuh
  // assembles a ring from the end state's events and its parent's, whose
  // nonces the end state has used too; a placement point's root 2 matches no
  // key). A nonce still free here has no receipt: the scan of the ring (up to
  // H receipts an event) cannot match and is not made. Results unchanged.
  bool kept_key = true;
  if (root) { const Cursor& cursor = s.roots[p.account]; kept_key = cursor.exhausted || p.nonce < cursor.next; }
  else kept_key = window_state(s.sessions[session].nonce, p.nonce) != NONCE_FREE;
#ifdef TC_BREAK_S5C_RECEIPT_SKIP
  kept_key = false;  // Broken build: the scan never runs (an exact retry is no longer answered from the ring).
#endif
  if (kept_key)
#endif
  for (uint32_t i = 0; i < s.receipt_count; ++i) {
    const auto& old = s.receipts[i];
    if (old.account == p.account && old.root == uint32_t(root) && old.nonce == p.nonce &&
        (root || old.session == p.session)) {
      if (!equal(old.request, id, 32)) return NONCE_CONFLICT;
      result = old.result; return RETRY;
    }
  }
  if (!root && !s.sessions[session].active) return REVOKED_SESSION;
  if (root) {
    // Root nonces are consecutive.
    const Cursor& cursor = s.roots[p.account];
    if (cursor.exhausted) return CORRUPT_STATE;
    if (p.nonce < cursor.next) return ALREADY_EXECUTED; // it ran; the ring no longer holds it
    if (p.nonce > cursor.next) return NONCE_GAP;
    // An R commitment (auth_wire.cuh) is a paired root's, whose requests are the execution tree's: MALFORMED here, as
    // the execution tree answers it for a Falcon-only root.
    if (r_committed(bytes)) return MALFORMED;
  } else {
    // A session's nonces: once each, inside or above the window.
    const auto state = window_state(s.sessions[session].nonce, p.nonce);
    if (state == NONCE_USED) return ALREADY_EXECUTED;
    if (state == NONCE_DEAD) return NONCE_EXPIRED;
  }
  // GRANT_KEYED: an Ed25519 key (scheme 0x01) installs as GRANT's does, from body
  // bytes 32..63. A Falcon key (0x02) needs its KEY parts, which this tree does not keep (nor OPEN's: the execution
  // tree's auth.cuh decides both), so it is KEY_INCOMPLETE here; any other scheme is SCHEME_REFUSED.
  const bool grant = grant_kind(p.kind);
  const uint8_t* granted = p.kind == GRANT_KEYED ? p.body + 32 : p.body;
  if (p.kind == GRANT_KEYED && p.body[0] != SCHEME_ED25519)
    return p.body[0] == SCHEME_FALCON ? KEY_INCOMPLETE : SCHEME_REFUSED;
  // The key check public_key_valid makes (it is public_key_point); the point
  // it leaves is what the session's table is built from below.
  if (grant && !crypto::ed25519::public_key_point(granted, scratch.prepare_work.row, scratch.ed)) return MALFORMED;
  // A grant needs a session slot. When the table is full it takes the slot of
  // the revoked session granted longest ago. With none revoked it is a market
  // rejection (NO_FREE_SLOT, since 12 November): it takes its position and
  // uses its root nonce, and installs nothing; before, it waited (no position).
  // Revoked sessions never act again either way: their key is gone with the slot.
  uint32_t slot = s.session_count;
  if (grant && s.session_count == S) {
    slot = S;
    for (uint32_t i = 0; i < S; ++i)
      if (!s.sessions[i].active && (slot == S || s.sessions[i].granted_at < s.sessions[slot].granted_at)) slot = i;
  }
#if TC_MAKER_SLOTS
  // With slots on, stream positions end at 2^63 - 1 (bit 63 marks slot quote ids).
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  result.kind = p.kind;
#if TC_MAKER_SLOTS
#if TC_COLLATERAL
  if (p.kind >= SLOT_ACTIVATE && p.kind <= SLOT_DISABLE) {  // auth::CASH (9) is not a slot request
#else
  if (p.kind >= SLOT_ACTIVATE) {
#endif
    // A slot control request (reference.apply_slot_request). A malformed body is
    // refused before any change (no position), as the reference does.
    slots::ControlResult control;
    // The request writes one record and pulls that slot's quotes: mark them first.
    uint32_t slot = slots::ld16(p.body), follows = kept_following(s);
    if (slot < slots::SLOT_BANK) slot_quotes_mark(s, follows, slot, slot + 1);
#if TC_NODE_TIME && !defined(TC_BREAK_NT_LAPSE_DECISIONS)
    auto taken = slots::apply_slot_request(slot_market(s), p.account, p.kind, p.body, true, s.node_time, slots::Rules{true}, control);
#else
    auto taken = slots::apply_slot_request(slot_market(s), p.account, p.kind, p.body, false, 0, slots::Rules{false}, control);
#endif
    if (taken == slots::TAKEN) kept_caught_up(s, follows);
    if (taken == slots::MALFORMED) return MALFORMED;
    if (taken != slots::TAKEN) return CORRUPT_STATE;
    result.control = control.control;
  } else
#endif
#if TC_COLLATERAL
  if (p.kind == TRADE || p.kind == CASH) {
#else
  if (p.kind == TRADE) {
#endif
#if TC_SETTLEMENT
    // Closed or Final: refused (MARKET_CLOSED, or its own validation reason).
#if TC_FORMAT_B && TC_COLLATERAL
    // Collateral: a withdraw is taken in every phase (collateral spec section 3.6).
    if (s.settle.record.phase != settle::PHASE_OPEN && !(p.kind == CASH && p.trade.op == OP_WITHDRAW))
      settle::refuse_closed(s.market, p.trade, result.trade, id); else
#elif TC_FORMAT_B
    if (s.settle.record.phase != settle::PHASE_OPEN) settle::refuse_closed(s.market, p.trade, result.trade, id); else
#else
    if (s.settle.record.phase != settle::PHASE_OPEN) settle::refuse_closed(s.market, p.trade, result.trade); else
#endif
#endif
#if TC_FORMAT_B
    execution.apply(&s.market, &p.trade, &result.trade, id);
#else
    execution.apply(&s.market, &p.trade, &result.trade);
#endif
  } else {
    ++s.market.executed;
    if (grant && p.nonce < s.roots[p.account].revoked) result.control = GRANT_BEFORE_REVOKE;
    else if (grant && slot == S) result.control = NO_FREE_SLOT;
    else if (grant) {
      // A revoke of the session being replaced, in this same request, cannot
      // occur: this is a grant. `session` indexed the old table and is unused here.
      auto& added = s.sessions[slot];
      if (slot == s.session_count) ++s.session_count;
      added = {}; added.account = p.account; added.id = p.nonce;
      added.granted_at = s.market.executed; added.active = 1;
      for (unsigned i = 0; i < 32; ++i) added.key[i] = granted[i];
      // The key passed the check above, and the table is built from the point
      // that check left in scratch.prepare_work.row (nothing between used it):
      // prepare's own second half, so the check and the build are not nested.
      if (!crypto::ed25519::fast::prepare_point<SESSION_TABLE>(added.key, added.table, scratch.prepare_z,
                                                       scratch.prepare_work))
        return CORRUPT_STATE;
    } else {
      if (session < S) s.sessions[session].active = 0;
      else result.control = SESSION_NOT_FOUND;
      s.roots[p.account].revoked = p.nonce + 1; // the watermark: this revocation
    }
  }
  if (root) consume(s.roots[p.account]);
  else if (session < S) window_use(s.sessions[session].nonce, p.nonce);
  result.position = s.market.executed;
  auto& saved = s.receipts[(result.position-1) % H];
  saved = {}; saved.account = p.account; saved.root = root;
  saved.session = root ? 0 : p.session; saved.nonce = p.nonce;
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  // Every check that could refuse this event ran before the first change above.
  if (!record(s, genesis, result)) return CORRUPT_STATE;
  return APPLIED;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply(State<R,S,H>& s,const Genesis<R>& genesis,
    const uint8_t* bytes,uint32_t length,Result& result,Scratch& scratch) {
  ScalarVerification verification;ScalarExecution execution;execution.kept=&s.kept;
#if TC_MAKER_SLOTS
  execution.bank_kept=&s.bank_kept;
#endif
  return apply_with(s,genesis,bytes,length,result,scratch,verification,execution);
}
// Questions about a pending request against a state, for the pool and the
// pacemaker. They decide nothing: the ordered admission above does.
// spent: it can never run on a history that extends this state.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool spent(const State<R,S,H>& s, const Parsed& p) {
  if (p.account >= R) return true;
#if TC_WORM_VM
  if (worm_vm_kind(p.kind) && unsigned_kind(p.kind)) return false;   // v2 parts and leader rows: no nonce
  if (p.kind == WORM_CONTROL && p.body[1] == 0) {                     // a hot control: its session's window
    for (uint32_t i = 0; i < s.session_count && i < S; ++i)
      if (s.sessions[i].account == p.account && s.sessions[i].id == p.session)
        return !s.sessions[i].active || window_state(s.sessions[i].nonce, p.nonce) != NONCE_FREE;
    return false;
  }
#endif
#if TC_MAKER_SLOTS
  if (!session_kind(p.kind)) return p.nonce < s.roots[p.account].next;
#else
  if (p.kind != TRADE) return p.nonce < s.roots[p.account].next;
#endif
  for (uint32_t i = 0; i < s.session_count && i < S; ++i)
    if (s.sessions[i].account == p.account && s.sessions[i].id == p.session)
      return !s.sessions[i].active || window_state(s.sessions[i].nonce, p.nonce) != NONCE_FREE;
  return false; // unknown here: its grant may not have run yet
}
// ready: it would take the next position if it were ordered now.
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool ready(const State<R,S,H>& s, const Parsed& p) {
  if (p.account >= R || s.session_count > S) return false;
#if TC_WORM_VM
  if (worm_vm_kind(p.kind) && unsigned_kind(p.kind)) return true;
  if (p.kind == WORM_CONTROL && p.body[1] == 0) {
    for (uint32_t i = 0; i < s.session_count; ++i)
      if (s.sessions[i].account == p.account && s.sessions[i].id == p.session)
        return s.sessions[i].active && window_state(s.sessions[i].nonce, p.nonce) == NONCE_FREE;
    return false;
  }
#endif
#if TC_MAKER_SLOTS
  if (!session_kind(p.kind)) {
#else
  if (p.kind != TRADE) {
#endif
    const auto& cursor = s.roots[p.account];
    if (cursor.exhausted || p.nonce != cursor.next) return false;
    return true; // a grant with no free slot runs too, to a rejection (NO_FREE_SLOT)
  }
  for (uint32_t i = 0; i < s.session_count; ++i)
    if (s.sessions[i].account == p.account && s.sessions[i].id == p.session)
      return s.sessions[i].active && window_state(s.sessions[i].nonce, p.nonce) == NONCE_FREE;
  return false;
}
