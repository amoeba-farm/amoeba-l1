// Part of auth.cuh, included only from there (inside namespace tc::auth).
// The ordered admission itself (apply_with), apply, and the pool's questions (spent, ready).

// The caps on the sessions a grant installs (NO_FREE_SLOT past them, as with every slot held): an account's live
// sessions (active, any scheme) and live Falcon sessions, and the term's Falcon session keys (PoolCounts.falcon,
// FALCON_INSTALL_CAP). So no account holds more than its share of the session table, and no Falcon grant needs a key
// pool entry the pool may not have.
#ifndef TC_SESSION_ACCOUNT_CAP
#define TC_SESSION_ACCOUNT_CAP 64
#endif
#ifndef TC_FALCON_ACCOUNT_CAP
#define TC_FALCON_ACCOUNT_CAP 16
#endif
constexpr uint32_t SESSION_ACCOUNT_CAP = TC_SESSION_ACCOUNT_CAP, FALCON_ACCOUNT_CAP = TC_FALCON_ACCOUNT_CAP;
static_assert(FALCON_ACCOUNT_CAP && FALCON_ACCOUNT_CAP <= SESSION_ACCOUNT_CAP, "the Falcon sessions are some of them");
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN bool session_caps_reached(const State<R,S,H>& s, uint32_t account, bool falcon) {
  if (falcon && s.pools.falcon >= FALCON_INSTALL_CAP) return true;
  uint32_t live = 0, falcons = 0;
  for (uint32_t i = 0; i < s.session_count; ++i) {
    const Session& v = s.sessions[i];
    if (v.account != account || !v.active) continue;
    ++live;
    if (session_falcon(v)) ++falcons;
  }
  return live >= SESSION_ACCOUNT_CAP || (falcon && falcons >= FALCON_ACCOUNT_CAP);
}
// Verification facts and deferred private replay may specialize these two
// operations. All ordered admission, retry and nonce rules stay in this body.
template<uint32_t R, uint32_t S, uint32_t H,typename Verification,typename Execution>
static __device__ __noinline__ Admission apply_with(State<R,S,H>& s, const Genesis<R>& genesis,
                                              const uint8_t* bytes, uint32_t length,
                                              Result& result, Scratch& scratch,
                                              Verification& verification,Execution& execution,
                                              const SessionTable* prepared_grant = nullptr,
                                              uint32_t* deferred_grant_slot = nullptr) {
  result = {};
#if TC_SETTLEMENT && TC_FORMAT_B
  settle_rebase(s);
#endif
#if TC_SETTLEMENT
  if (settle::is_import(bytes, length)) return apply_import(s, genesis, bytes, length, result, scratch);
#endif
#if TC_COLLATERAL && TC_FORMAT_B
#if TC_MARKET_TRANSFER
  if (transfer_request(bytes,length)) return apply_transfer_credit(s,genesis,bytes,length,result,scratch);
#endif
  if (bridge_chain::is_deposit(bytes, length)) return apply_bridge_deposit(s, genesis, bytes, length, result, scratch);
#if TC_WORM_VM && !TC_UNIFIED_WORM_VM
  // Kind 23 WORM_FUND, kind 12's form: bridged AMBA into an owner's worm-stake funds (worm/worm_vm_fund.cuh).
  if (bridge_chain::is_fund(bytes, length)) return apply_worm_vm_fund(s, genesis, bytes, length, result, scratch);
#endif
#if TC_SPOT || TC_UNIFIED
  // Kind 23 on a spot market: the validators' observed AMBA into the base (bridge_chain.cuh apply_bridge_deposit);
  // on the unified engine into the row's amba.
  if (bridge_chain::is_fund(bytes, length)) return apply_bridge_deposit(s, genesis, bytes, length, result, scratch);
#endif
#endif
#if TC_WORM_GUARD
  if (worm::is_worm(bytes, length)) return apply_worm(s, genesis, bytes, length, result, scratch, verification);
#endif
#if TC_LIST_STREAM && !TC_UNIFIED
  if (s.market.market == settle::LIST_STREAM) return WRONG_MARKET;  // no book: list rows only (section 8.1)
#endif
  auto& p = scratch.parsed;
  if (!parse(bytes, length, p)) return MALFORMED;
  if (!equal(bytes+32, signing_chain(genesis.id), 32)) return WRONG_GENESIS;
#if !TC_UNIFIED
  // (The unified engine: a request names a section, and the engine answers one naming no live section, BAD_MARKET,
  // with a chain position: contract 3.1 and 14.1. The chain id the signature binds names the chain.)
  if (p.market != s.market.market) return WRONG_MARKET;
#endif
  if (p.account >= R) return UNKNOWN_ACCOUNT;
  if (!consistent(s)) return CORRUPT_STATE;
#if TC_WORM_VM
  // A worm's sub-account is the VM's alone: nothing its slot signs or sends acts (docs/worm.md, section 6).
  // (A leader row's account field is always 0 and names no signer: not checked.)
#if TC_UNIFIED_WORM_VM
  // On a unified chain the bank is the engine's (worm/worm_vm_unified.cuh), and a worm's sub-account the same rule's.
  if (!worm_vm_row(p.kind) && s.market.worm_open && tc_worm::coreb::is_bound(s.market.worm, p.account)) {
#else
  if (!worm_vm_row(p.kind) && tc_worm::coreb::is_bound(s.worm_vm, p.account)) {
#endif
    result.control = 2u << 8 | 8u; return WORM_REFUSED;
  }
  // (A tick places its orders inside its own event: there is no open group for a later row to end. 9 December.)
  if (p.kind == WORM_UPLOAD_PART) return apply_worm_vm_part(s, genesis, bytes, p, result);
  if (p.kind == WORM_TICK) return apply_worm_vm_tick(s, genesis, bytes, p, result);
#endif
  if (p.kind == KEY || p.kind == OPEN || p.kind == OPEN_PAIR) return apply_key(s, genesis, bytes, p, result, scratch);
  // SLH_PART: a piece of a paired root's backup signature (apply_slh_part). A piece that is not the last ends here; the
  // last one's root request is applied by the rest of this body in its place (`backup`: its Falcon signature was
  // checked when its context opened; it opens no context again), and its context is dropped once it applied.
  uint8_t backup_request[BACKUP_SIGNED_BYTES + 4], piece_id[32];
  bool backup = false;
  if (p.kind == SLH_PART) {
    uint32_t backup_length = 0;
    const Admission piece = apply_slh_part(s, genesis, bytes, p, result, backup_request, backup_length, piece_id);
    if (piece != APPLIED || !backup_length) return piece;
    bytes = backup_request; length = backup_length; backup = true;
    if (!parse(bytes, length, p) || p.account >= R || p.kind == SLH_PART || p.kind == TRADE) return CORRUPT_STATE;
  }
#if TC_MAKER_SLOTS
  const bool root = !session_kind(p.kind);
#elif TC_WORM_VM
  // A WORM_CONTROL signed with the owner's hot session (authority byte 0: PAUSE) is a session request.
  const bool root = p.kind != TRADE && !(p.kind == WORM_CONTROL && p.body[1] == 0);
#else
  const bool root = p.kind != TRADE;
#endif
  // A slot with no root key yet (one that opens on the chain) takes nothing root-signed but its OPEN.
  if (root && !root_keyed(s, p.account)) return UNKNOWN_ACCOUNT;
  uint32_t session = S;
  for (uint32_t i = 0; i < s.session_count; ++i)
    if (s.sessions[i].account == p.account && s.sessions[i].id == p.session) { session = i; break; }
  if (root) {
    const uint8_t* key = root_key(s, genesis, p.account);
    if (!key) return CORRUPT_STATE;  // an opened slot whose key bytes here are not the ones the state names
    if (!backup && scheme_deprecated(s, SCHEME_FALCON)) {
      // Falcon deprecated (scheme_deprecate): a Falcon-only root acts no more; a paired root's request is decided by its
      // SLH-DSA pieces alone, its Falcon signature not checked (it opens its backup context below).
      if (!root_slh(s, genesis, p.account)) return SCHEME_REFUSED;
    } else if (!backup && !verification.verify(true,key,bytes,length,p,scratch)) return BAD_SIGNATURE;
  } else {
    if (session == S) return UNKNOWN_SESSION;
    const Session& signer = s.sessions[session];
    // A session of a deprecated scheme signs nothing any more (checked before its signature).
    if (scheme_deprecated(s, session_falcon(signer) ? SCHEME_FALCON : SCHEME_ED25519)) return SCHEME_REFUSED;
    if (session_falcon(signer)) {
      // A Falcon session (GRANT_KEYED 0x02): its key from this validator's table, the way its record names, tagged
      // with the hash the state names and unchanged while it was used (else CORRUPT_STATE, as for a root key it
      // cannot name), and a det512 signature: `verification`'s falcon_session, which takes a checked Falcon session
      // fact (parallel::FactVerification, profile 3) of exactly these bytes and this key, else checks it here.
      FalconKeyRead key;
      if (!falcon_key_read(signer, session, key)) return CORRUPT_STATE;
      const bool valid = verification.falcon_session(key.key, bytes, length, p, scratch.falcon);
      if (!falcon_key_kept(key)) return CORRUPT_STATE;
      if (!valid) return BAD_SIGNATURE;
    } else {
      if (!session_ed25519(signer)) return CORRUPT_STATE;  // a mark no grant writes
      // An Ed25519 session signs with exactly 64 bytes (a TRADE may carry up to 713 since the Falcon sessions).
      if (p.signature_len != 64) return BAD_SIGNATURE;
#if TC_CB_LAZY_KEY_TABLES
      if (!verification.verify(false,signer.key,bytes,length,p,scratch,
                               lazy_table_if_hot(session, signer.key))) return BAD_SIGNATURE;
#else
      if (!verification.verify(false,signer.key,bytes,length,p,scratch,&signer.table)) return BAD_SIGNATURE;
#endif
    }
  }
  uint8_t id[32]; Sha256 hash;
  const uint8_t request_domain[32] = "amoeba/tensor/request/v1";
#if defined(TC_SHA_WORDS) && TC_SHA_WORDS
  // P4.3: the same 32 bytes, the message read a word at a time (tc.cuh sha_domain_words).
  (void)hash; sha_domain_words(request_domain, bytes, p.signed_len, id);
#else
  sha_init(&hash); sha_update(&hash, request_domain, 32); sha_update(&hash, bytes, p.signed_len); sha_final(&hash, id);
#endif
  // The root request a context's last piece hands back: from here its event is the piece's (apply_slh_part): its leaf,
  // receipt and reply bind the piece's id, which its sender sent; the root request's own id was the context's.
  uint8_t root_id[32];
  for (uint32_t i = 0; i < 32; ++i) root_id[i] = id[i];
  if (backup) for (uint32_t i = 0; i < 32; ++i) id[i] = piece_id[i];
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
    // The R commitment (auth_wire.cuh): a paired root's request carries one, a Falcon-only root's does not (MALFORMED
    // either way round). After the ring and the nonce rules, so an exact retry keeps its answer across a ROOT_CHANGE,
    // and the fast paths' refusals of a control (parallel/admit.cuh refused_control) come first here too.
    if (!backup && (root_slh(s, genesis, p.account) != nullptr) != r_committed(bytes)) return MALFORMED;
  } else {
    // A session's nonces: once each, inside or above the window.
    const auto state = window_state(s.sessions[session].nonce, p.nonce);
    if (state == NONCE_USED) return ALREADY_EXECUTED;
    if (state == NONCE_DEAD) return NONCE_EXPIRED;
  }
#if TC_UNIFIED
  // MOVE (contract 14.8, shared-usdc 10's rule for an IN): a destination past the roots is MALFORMED (its row could
  // not carry: an opening takes R rows); with an open tag T, the slot credited is the requested one when it is
  // keyless and bound to T, or bound to nothing with an empty row, else the next such in d+1 .. R-1, 0 .. d-1; none:
  // ACCOUNT_TAKEN (no position). The engine is handed that slot; a tag of another form is the engine's BAD_FORMAT.
  const bool moving = p.kind == CASH && p.trade.op == uni::OP_MOVE;
  uint32_t move_slot = 0;
  uint64_t move_tag = 0;
  if (moving) {
    if (p.trade.target >= R) return MALFORMED;
    move_slot = uint32_t(p.trade.target);
    const uint64_t tag = p.trade.reserved[1];
    if (tag && (tag & 7) == 1) {
      uint32_t found = R;
      for (uint32_t i = 0; i < R && found == R; ++i) {
        const uint32_t b = (move_slot + i) % R;
        if (!root_keyed(s, b) &&
            (s.roots[b].revoked == tag || (!s.roots[b].revoked && !s.market.rows[b].usdc && !s.market.rows[b].amba)))
          found = b;
      }
      if (found == R) return ACCOUNT_TAKEN;
      move_slot = found; move_tag = tag;
    }
  }
#endif
  // A grant's key: GRANT's body, GRANT_KEYED's bytes 32..63 (the Ed25519 key, or sha256 of the Falcon key). Its
  // scheme mark (Session.pad_align): 0 Ed25519, SCHEME_FALCON. A GRANT_KEYED of another scheme is SCHEME_REFUSED,
  // one of scheme 0x02 needs both KEY parts of its key pending for its account (KEY_INCOMPLETE; apply_key's rule
  // for an OPEN), and an Ed25519 key passes the check below.
  const bool grant = grant_kind(p.kind);
  const uint8_t* granted = p.kind == GRANT_KEYED ? p.body + 32 : p.body;
  uint32_t mark = 0, parts = PENDING_KEYS;
  // A grant of a deprecated session scheme (GRANT and GRANT_KEYED 0x01: Ed25519; 0x02: Falcon) is SCHEME_REFUSED.
  if (grant && scheme_deprecated(s, p.kind == GRANT_KEYED && p.body[0] == SCHEME_FALCON ? SCHEME_FALCON : SCHEME_ED25519))
    return SCHEME_REFUSED;
  if (p.kind == GRANT_KEYED) {
    if (p.body[0] == SCHEME_FALCON) {
      mark = SCHEME_FALCON;
      parts = pending_entry(s, p.account, granted);
      if (parts == PENDING_KEYS || s.pending[parts].have != 3) return KEY_INCOMPLETE;
      const uint8_t* key = &s.pending[parts].part[0][0];
      if (key[0] != 9 || crypto::falcon::modq_decode(scratch.falcon.key, 9, key + 1, crypto::falcon::PUBLIC_BYTES - 1) !=
                             crypto::falcon::PUBLIC_BYTES - 1) return MALFORMED;
    } else if (p.body[0] != SCHEME_ED25519) {
      return SCHEME_REFUSED;
    }
  }
  // The key check public_key_valid makes (it is public_key_point); the point
  // it leaves builds the session's table below. Scalar admission only reuses
  // a prepared table for GRANT. A keyed Ed25519 grant checks its body offset here.
  const bool reuse_grant = p.kind == GRANT && prepared_grant &&
      crypto::ed25519::fast::matches(p.body, 32, *prepared_grant);
  if (grant && !mark && !reuse_grant &&
      !crypto::ed25519::public_key_point(granted, scratch.prepare_work.row, scratch.ed)) return MALFORMED;
  // ROOT_CHANGE (docs/keys-and-identity.md): the new Falcon key's KEY parts pending for the account
  // (KEY_INCOMPLETE, as an OPEN's), and a Falcon-512 public key (header byte 9, coefficients below q: MALFORMED).
  uint32_t change_parts = PENDING_KEYS;
  if (p.kind == ROOT_CHANGE) {
    // Falcon deprecated: a change to a Falcon-only pair would leave a root that can never act again.
    if (scheme_deprecated(s, SCHEME_FALCON) && !any_byte(p.body + 32, SLH_KEY_BYTES)) return SCHEME_REFUSED;
    change_parts = pending_entry(s, p.account, p.body);
    if (change_parts == PENDING_KEYS || s.pending[change_parts].have != 3) return KEY_INCOMPLETE;
    const uint8_t* key = &s.pending[change_parts].part[0][0];
    if (key[0] != 9 || crypto::falcon::modq_decode(scratch.falcon.key, 9, key + 1, crypto::falcon::PUBLIC_BYTES - 1) !=
                           crypto::falcon::PUBLIC_BYTES - 1) return MALFORMED;
  }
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
  // The same rejection, NO_FREE_SLOT, for a grant that would install a session past a cap (session_caps_reached): the
  // account's live sessions, its live Falcon sessions, or for a Falcon session the term's Falcon keys.
  if (grant && slot != S && !(p.nonce < s.roots[p.account].revoked) &&
      session_caps_reached(s, p.account, mark == SCHEME_FALCON))
    slot = S;
#if TC_MAKER_SLOTS
  // With slots on, stream positions end at 2^63 - 1 (bit 63 marks slot quote ids).
  if (s.market.executed >= slots::POSITION_LAST) return POSITION_EXHAUSTED;
#else
  if (s.market.executed == UINT64_MAX) return POSITION_EXHAUSTED;
#endif
  // A paired root (an SLH-DSA half: docs/keys-and-identity.md): every rule above passed, so the request
  // opens its backup context instead of applying (backup_open); it applies when its last SLH_PART verifies.
  // The term's cap on ROOT_CHANGEs (PoolCounts.changed), as OPEN's (apply_key).
  if (p.kind == ROOT_CHANGE && s.pools.changed >= CHANGED_INSTALL_CAP) return KEY_POOL_FULL;
  if (root && !backup && root_slh(s, genesis, p.account)) return backup_open(s, genesis, bytes, p, id, result);
  // A ROOT_CHANGE that applies writes its pair into this validator's changed_keys here, before the first change (way:
  // the one the slot's cursor does not name), at the position it takes.
  uint32_t change_way = 0;
  if (p.kind == ROOT_CHANGE) {
    const Cursor& cursor = s.roots[p.account];
    change_way = cursor_changed(cursor) ? cursor_way(cursor) ^ 1u : 0u;
    // Its number in this term for the slot: one more than the change the cursor names (a cursor names a change only
    // within the term that made it: a term opens with every cursor's `opened` zero).
    uint32_t changes = 1;
    if (cursor_changed(cursor)) {
      const ChangedKey* named = changed_key(cursor, p.account);
      if (!named) return CORRUPT_STATE;
      changes = uint32_t(named->changes[0]) | uint32_t(named->changes[1]) << 8 | uint32_t(named->changes[2]) << 16 |
                uint32_t(named->changes[3]) << 24;
      if (changes == UINT32_MAX) return CORRUPT_STATE;
      ++changes;
    }
    if (!changed_key_write(p.account, change_way, p.body, &s.pending[change_parts].part[0][0], p.body + 32,
                           s.market.executed + 1, genesis.id, changes)) return CORRUPT_STATE;
    ++s.pools.changed;
  }
  // A Falcon grant that installs (not GRANT_BEFORE_REVOKE, not NO_FREE_SLOT) writes its key into this validator's
  // table here, after the last refusal and before the first change: only a grant that applies writes one, and a
  // validator that cannot write it stops (CORRUPT_STATE) with nothing changed. Its way: the one the session this
  // state holds in the slot does not use (a reused slot's revoked Falcon session keeps its key), else 0.
  uint32_t way = 0;
  if (mark == SCHEME_FALCON && slot < s.session_count && session_falcon(s.sessions[slot]))
    way = session_way(s.sessions[slot]) ^ 1u;
  if (mark == SCHEME_FALCON && !(p.nonce < s.roots[p.account].revoked) && slot != S) {
    if (!falcon_key_write(slot, way, granted, &s.pending[parts].part[0][0])) return CORRUPT_STATE;
    ++s.pools.falcon;
  }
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
#if TC_UNIFIED
    // The unified engine (contract 3 and 14.8): every phase, credit-owner and market rule is the engine's, per section.
    // A MOVE's destination was resolved above (move_slot); its funding word is set once the engine moved the money.
    if (moving) p.trade.target = move_slot;
    execution.apply(&s.market, &p.trade, &result.trade, id);
    if (moving && move_tag && result.trade.status == STATUS_ACCEPTED) s.roots[move_slot].revoked = move_tag;
#else
#if TC_SETTLEMENT
    // Closed or Final: refused (MARKET_CLOSED, or its own validation reason).
#if TC_FORMAT_B && TC_COLLATERAL
    // Collateral: a withdraw is taken in every phase (collateral spec section 3.6).
#if TC_MARKET_TRANSFER
    if (p.kind==CASH && p.trade.op==OP_TRANSFER_OUT)
      merkle::apply_event_kept(&s.market,&s.kept,&p.trade,&result.trade,id,root_id,p.body+16);
    else
#endif
    if (s.settle.record.phase != settle::PHASE_OPEN && !(p.kind == CASH && p.trade.op == OP_WITHDRAW))
      settle::refuse_closed(s.market, p.trade, result.trade, id); else
#elif TC_FORMAT_B
    if (s.settle.record.phase != settle::PHASE_OPEN) settle::refuse_closed(s.market, p.trade, result.trade, id); else
#else
    if (s.settle.record.phase != settle::PHASE_OPEN) settle::refuse_closed(s.market, p.trade, result.trade); else
#endif
#endif
#if TC_CREDIT
    // The credit owner's limit order while it borrows: refused here, in ordered admission, so no execution path
    // (the walk, the engine's lanes) runs it (docs/markets.md). The parallel admission
    // sends such a request here as a barrier (parallel/admit.cuh admit_static). Its cancels and cash pass.
    if (p.kind == TRADE && settle::credit_refuses(s.market, p.trade)) settle::refuse_credit(s.market, p.trade, result.trade, id); else
#endif
#if TC_FORMAT_B
    execution.apply(&s.market, &p.trade, &result.trade, id);
#else
    execution.apply(&s.market, &p.trade, &result.trade);
#endif
#endif  // TC_UNIFIED
#if TC_WORM_VM
  } else if (p.kind == WORM_REGISTER || p.kind == WORM_CONTROL) {
    // Every v2 rule before the first change (refused: no position, the nonce unused); applied: the effects, then the
    // position, the nonce and the receipt below, its leaf binding the manifest head (record).
#if TC_UNIFIED_WORM_VM
    // The engine's (worm/worm_vm_unified.cuh): applied, it took the bank section's position and the chain's (the
    // engine's count) and formed the leaf binding `id` and the manifest head after it.
    const Admission v2 = apply_worm_vm_signed(s, p, id, result);
    if (v2 != APPLIED) return v2;
#else
    const Admission v2 = apply_worm_vm_signed(s, p, result);
    if (v2 != APPLIED) return v2;
    ++s.market.executed;
#endif
  } else {
#else
  } else {
#endif
    ++s.market.executed;
    if (grant && p.nonce < s.roots[p.account].revoked) result.control = GRANT_BEFORE_REVOKE;
    else if (grant && slot == S) result.control = NO_FREE_SLOT;
    else if (grant && mark == SCHEME_FALCON) {
      // A Falcon session: its record names its key by hash and way (written into falcon_keys above), and its KEY parts
      // are consumed. No Ed25519 point or table: none of its requests is ever checked with one.
      auto& added = s.sessions[slot];
      if (slot == s.session_count) ++s.session_count;
      added.account = p.account; added.id = p.nonce;
      added.granted_at = s.market.executed; added.active = 1; added.nonce = {};
      added.pad_align = SCHEME_FALCON | (uint64_t(way) << 8);
      for (unsigned i = 0; i < 32; ++i) added.key[i] = granted[i];
      s.pending[parts] = {};
    } else if (grant) {
      // A revoke of the session being replaced, in this same request, cannot
      // occur: this is a grant. `session` indexed the old table and is unused here.
      auto& added = s.sessions[slot];
      if (slot == s.session_count) ++s.session_count;
      added.account = p.account; added.id = p.nonce;
      added.granted_at = s.market.executed; added.active = 1; added.nonce = {};
      added.pad_align = 0;   // Ed25519 (a reused slot may have held a Falcon session)
      for (unsigned i = 0; i < 32; ++i) added.key[i] = granted[i];
      // The key passed the check above, and the table is built from the point
      // that check left in scratch.prepare_work.row (nothing between used it):
      // prepare's own second half, so the check and the build are not nested.
#if TC_CB_LAZY_KEY_TABLES
      if (reuse_grant) {
        if (deferred_grant_slot) *deferred_grant_slot = slot;
        // Ensure Tier-1 point is populated for this slot.
        if (!lazy_point_if_ready(slot, added.key)) {
          if (!crypto::ed25519::public_key_point(added.key, scratch.prepare_work.row, scratch.ed))
            return CORRUPT_STATE;
          lazy_install_point(slot, added.key, scratch.prepare_work.row);
        }
      } else {
        lazy_install_point(slot, added.key, scratch.prepare_work.row);
      }
#else
      if (reuse_grant) {
        if (deferred_grant_slot) *deferred_grant_slot = slot;
        else added.table = *prepared_grant;
      } else if (!crypto::ed25519::fast::prepare_point<SESSION_TABLE>(
                   added.key, added.table, scratch.prepare_z, scratch.prepare_work))
        return CORRUPT_STATE;
#endif
    } else if (p.kind == ROOT_CHANGE) {
      // The slot's root is the new pair from here: its cursor names the changed key, the opened root takes the change
      // record, every session of the account is revoked (dead for good, as any revoked session), its parts consumed.
      Cursor& cursor = s.roots[p.account];
      cursor.opened = changed_tag(p.body, change_way);
      pair_step(s.opened_root, true, p.account, p.body, p.body + 32);
      for (uint32_t i = 0; i < s.session_count && i < S; ++i)
        if (s.sessions[i].account == p.account) s.sessions[i].active = 0;
      cursor.revoked = p.nonce + 1;
      s.pending[change_parts] = {};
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
  saved = {}; saved.account = p.account; saved.root = backup ? 2u : uint32_t(root);   // a last piece's: apply_slh_part
#if TC_COLLATERAL
  if (p.kind==CASH) {
    saved.cash_op=p.trade.op;
#if TC_MARKET_TRANSFER
    if (backup || (p.trade.op==OP_TRANSFER_OUT && result.trade.notional)) {
      auto& row=save_cash(saved,result.position,id,root_id);
      if (p.trade.op==OP_TRANSFER_OUT && result.trade.notional) {
        auto* x=xfer::section(s.market); auto* l=xfer::lane(x,xfer::peer(x,uint32_t(p.trade.target)));
        row.dest=p.trade.target; row.seq=xfer::read(l+40,8);
        row.after_lo=xfer::read(l+56,8); row.after_hi=xfer::read(l+64,8); row.open_tag=p.trade.reserved[1];
      }
    }
#endif
  }
#endif
#if TC_SPOT || TC_UNIFIED
  saved.session = root ? root_receipt_word(p.kind, p.trade.op, p.trade.side) : p.session; saved.nonce = p.nonce;
#else
  saved.session = root ? root_receipt_word(p.kind, p.trade.op) : p.session; saved.nonce = p.nonce;
#endif
  for (unsigned i = 0; i < 32; ++i) saved.request[i] = id[i];
  if (s.receipt_count < H) ++s.receipt_count;
  // Every check that could refuse this event ran before the first change above.
  if (!record(s, genesis, result)) return CORRUPT_STATE;
#if TC_COLLATERAL
  static_assert(BACKUP_CASH_SLOTS >= H, "the paired-withdraw table must outlive the receipt ring");
  if (backup && p.kind == CASH) backup_cash_record(result.position, piece_id, root_id);
#endif
  if (backup) {   // the root request of a backup context applied: the context is done
    if (BackupContext* done = backup_find(s, p.account)) { done->at = 0; backup_changed(s, *done, true); }
  }
  return APPLIED;
}
template<uint32_t R, uint32_t S, uint32_t H>
static __device__ __noinline__ Admission apply(State<R,S,H>& s,const Genesis<R>& genesis,
    const uint8_t* bytes,uint32_t length,Result& result,Scratch& scratch) {
#if TC_UNIFIED
  ScalarVerification verification;ScalarExecution execution;execution.marks=unified_marks(s);
#else
  ScalarVerification verification;ScalarExecution execution;execution.kept=&s.kept;
#endif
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
  if (p.kind == KEY) return false;  // no nonce: a part can always be sent
#if TC_WORM_VM
  if (unsigned_kind(p.kind)) return false;   // v2 parts and leader rows have no nonce either
  if (p.kind == WORM_CONTROL && p.body[1] == 0) {   // a hot control: its session's window, as a trade's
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
  if (p.kind == KEY) return true;
#if TC_WORM_VM
  if (unsigned_kind(p.kind)) return true;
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
