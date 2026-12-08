// Window acknowledgements (S5c) and held windows: accept_window's lanes, held resume, held_mark,
// rerun_window.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
#if TC_S5C_WINDOW_ACK
// S5c (19 November): this follower holds the window piece of (signer, term)
// whose first leaf is at `first` (window tree `tree`): said to the signer in
// one WINDOW_HELD message, with the newest pieces before it of the same signer
// (ACK_ENTRIES at most: one frame). Unsigned: it only ends retransmissions,
// which a lost frame does too. Header, u32 count, then per piece u64 term,
// first position, the tree's first 8 bytes.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void window_ack(Actor<R,S,H,B,N,Bytes>& a, uint32_t signer, uint64_t term, uint64_t first, uint64_t tree) {
  if (signer >= N || signer == a.link.identity) return;
  const uint32_t at = uint32_t(a.ack_count++ % a.ACK_ENTRIES);
  a.ack_first[at] = first; a.ack_term[at] = term; a.ack_tree[at] = tree; a.ack_signer[at] = signer;
  auto w = start_message(a, WINDOW_HELD);
  const uint32_t held = a.ack_count < a.ACK_ENTRIES ? uint32_t(a.ack_count) : a.ACK_ENTRIES;
  uint32_t n = 0;
  for (uint32_t k = 0; k < held; ++k) if (a.ack_signer[(a.ack_count - 1 - k) % a.ACK_ENTRIES] == signer) ++n;
  w.u32(n);
  for (uint32_t k = 0; k < held; ++k) {
    const uint32_t e = uint32_t((a.ack_count - 1 - k) % a.ACK_ENTRIES);
    if (a.ack_signer[e] != signer) continue;
    w.u64(a.ack_term[e]); w.u64(a.ack_first[e]); w.u64(a.ack_tree[e]);
  }
  if (emit(a, SLOT_WINDOW_ACK, w, uint64_t(1) << signer)) ++a.acks_sent;
}
// A follower's WINDOW_HELD (window_ack): each piece it names that this
// validator still sends it, in a window slot holding exactly that piece, is no
// longer sent to it (transport::end_destination). Anything else is ignored.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool accept_window_held(Actor<R,S,H,B,N,Bytes>& a, uint32_t source, wire::Reader& reader) {
  if (source >= N || source == a.link.identity) return false;
  const uint32_t n = reader.u32();
  if (!reader.ok || n > a.ACK_ENTRIES || reader.size - reader.used != 24ull * n) return false;
  for (uint32_t k = 0; k < n; ++k) {
    const uint64_t term = reader.u64(), first = reader.u64(), tree = reader.u64();
    ++a.acks_in;
    for (uint32_t i = 0; i < H; ++i) {
#if TC_S5B_SLOT_MASK
      i = transport::occupied_from(a.link, SLOT_TENTATIVE + i);
      if (i >= SLOT_TENTATIVE + H) break;
      i -= SLOT_TENTATIVE;
#endif
      const auto& o = a.link.outgoing[SLOT_TENTATIVE + i];
      if (!o.length || a.window_slot_first[i] != first || a.window_slot_term[i] != term || a.window_slot_tree[i] != tree) continue;
      if (o.destinations >> source & 1) {
        ++a.acks_matched;
#if TC_S5C_DIAG_FATE
        fate_lead_slot(a.link.identity, i, uint64_t(1) << source, LFATE_ACKED);
#endif
        transport::end_destination(a.link, SLOT_TENTATIVE + i, source);
      }
      break;
    }
  }
  return reader.ok;
}
#endif
// (c): a window of receipts in one message. Every leaf is hashed, the tree
// over them must be the head's and the head's signature valid (once); then
// each leaf goes through take_receipt in order, as the receipt it is. A leaf
// that this follower would execute stops the window there when its execution
// waits for the grid (the runtime's job; the rest come again with the
// window's retransmission). Refused whole: a leaf not under the head, a
// truncated or over-long message, a count other than the head's.
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
// The piece's leaves the grid made for exactly this message (receipts.cuh
// WindowPre): into window_leaves, the reader past them, `receipt` holding the last leaf as the lane's
// loop leaves it. False (the lane's loop runs) for any other message or when a leaf failed there.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool window_pre_use(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader, TentativeReceipt& receipt,
                                                   uint32_t count, uint32_t at, bool verified, bool& taken) {
  auto& w = tc_window_pre; taken = false;
  if (!w.ready || w.owner != &a) return false;
  w.ready = 0;
  if (verified || w.bytes != reader.data || w.size != reader.size || w.base != reader.used || w.count != count || w.at != at ||
      w.first != receipt.first || w.arrival_size != receipt.arrival.size || !reader.ok) { atomicAdd(&tc_window_pre_counts[2], 1ull); return false; }
  if (w.failed) { atomicAdd(&tc_window_pre_counts[3], 1ull); return false; }
  for (uint32_t i = 0; i < count; ++i) copy32(a.window_leaves[i], w.leaves[i]);
  reader.used = w.base + (count - 1) * WINDOW_LEAF_BYTES; decode_window_leaf(reader, receipt, at + count - 1);
  taken = true; atomicAdd(&tc_window_pre_counts[1], 1ull); return true;
}
#endif
#if defined(TC_LANE_RERUN_SKIP) && TC_LANE_RERUN_SKIP
#if !(defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES) || !TC_S5C_HELD_RESUME || TC_LYING_PROOF || TC_S5C_DIAG_FATE
#error "TC_LANE_RERUN_SKIP: with the window leaves' fixed leaf size, held resume, no lying proof or fate diagnostic"
#endif
#endif
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
// Section 14: a fingerprint of a held window's bytes (not a signature: the store is this
// validator's own memory). Each 8-byte group is folded in by an xor and an odd multiply and a
// shift-xor, all bijections of the running value, so a change confined to one group always
// changes the result; wider changes do with overwhelming likelihood.
TC_FN uint64_t held_sum_of(const uint8_t* p, uint32_t n) {
  uint64_t x = 0x9e3779b97f4a7c15ull ^ n, w = 0;
  for (uint32_t i = 0; i < n; ++i) {
    w = (w << 8) | p[i];
    if ((i & 7) == 7) { x = (x ^ w) * 0x100000001b3ull; x ^= x >> 29; w = 0; }
  }
  x = (x ^ w) * 0x100000001b3ull; x ^= x >> 29;
  return x;
}
#endif
#if (defined(TC_TEST_HELD_TAMPER) && TC_TEST_HELD_TAMPER) || (defined(TC_TEST_PROOF_SWAP) && TC_TEST_PROOF_SWAP)
#if !(defined(TC_LANE_DIAG) && TC_LANE_DIAG)
#error "TC_TEST_HELD_TAMPER / TC_TEST_PROOF_SWAP count into the lane diagnostic (TC_LANE_DIAG)"
#endif
// TEST builds only (section 14): broken input for the "not verified again" paths. Counts, in the
// lane diagnostic of the owner (words 120-125): held windows changed after they were held, of those
// refused (accept_window never reached its leaves), let through; proofs swapped under a later leaf,
// refused at exit 1, any other outcome.
__device__ unsigned tc_test_tampers, tc_test_swaps, tc_test_passed;
// Per tamper (16): its trace through accept_window (words: length, held_next, byte changed, leaves'
// start, count, at, skip, verified, reached the leaves (| 2 pre-taken), the last leaf's arrival
// number decoded, passed, the first leaf's exit | ok << 8). tc_test_cur: the tamper being run.
__device__ unsigned tc_test_cur = 99;
__device__ unsigned long long tc_test_seen[16];
__device__ unsigned long long tc_test_trace[16][12];
#define TC_TEST_TRACE(w, v) do { if (tc_test_cur < 16) tc_test_trace[tc_test_cur][w] = (unsigned long long)(v); } while (0)
__device__ inline void tc_test_count(unsigned k) { if (::tc::lane::owner < 8 && !blockIdx.x && !threadIdx.x) ::tc::lane::diag[::tc::lane::owner][k] += 1; }
#endif
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution=ScalarTentativeExecution>
// S5c: `resume` (a held window's held_next, from rerun_window): the window was
// verified when it was kept (byte for byte), so it is not hashed and verified
// again, and its first *resume leaves (taken, waiting on nothing) are not taken
// again: a rerun did that work for every held leaf at every turn the follower's
// stream moved (O(held leaves) a turn). Written back: the new first leaf to take.
#if TC_S5C_HELD_RESUME
static __device__ __noinline__ bool accept_window(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader,Execution execution={},uint32_t* resume=nullptr) {
#else
static __device__ __noinline__ bool accept_window(Actor<R,S,H,B,N,Bytes>& a, wire::Reader& reader,Execution execution={}) {
#endif
#if defined(TC_DECISION_TIME) && TC_S5C_DIAG_RECEIPT
  TC_DT_SPAN(WIN_OWN);
#endif
  auto& receipt=a.receipt; auto& proof=a.scratch.high;
#if TC_S5C_DIAG_FATE
  uint64_t fate_lo = 1, fate_hi = 0; // the leaves decoded so far (none)
#endif
  decode_window_head(reader,receipt); wire::decode(reader,proof);
  const uint32_t count=reader.u32(), requests=reader.u32();
#if TC_RECEIPT_PIECES
  // S5b: one piece of a window (verify_piece): its leaves are the window's
  // from piece.first; each is the receipt of its index in the window.
  auto& piece=a.window_piece; decode_window_piece(reader,piece);
#if TC_S5C_DIAG_SKIPS
  if (!reader.ok || !count || count>H || !piece_shape(receipt.leaves,piece.first,count) || requests) { TC_WINDOW_REFUSED(a,0,count); return false;}
#else
  if (!reader.ok || !count || count>H || !piece_shape(receipt.leaves,piece.first,count) || requests) return false;
#endif
  const uint32_t at=piece.first;
#else
  // A window with request bodies is no longer a form an honest leader sends:
  // refused, as kind 7 is (13 November).
#if TC_S5C_DIAG_SKIPS
  if (!reader.ok || !count || count>H || receipt.leaves!=count || requests) { TC_WINDOW_REFUSED(a,1,count); return false;}
#else
  if (!reader.ok || !count || count>H || receipt.leaves!=count || requests) return false;
#endif
  const uint32_t at=0;
#endif
  const auto start=reader;
  const TentativeReceipt head=receipt;
#if defined(TC_TEST_HELD_TAMPER) && TC_TEST_HELD_TAMPER
  TC_TEST_TRACE(3, start.used); TC_TEST_TRACE(4, count); TC_TEST_TRACE(5, at);
#endif
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  bool pre_taken = false;
#endif
#if TC_S5C_HELD_RESUME
  uint32_t skip = resume ? *resume : 0, done = 0;
  if (skip > count) skip = 0;
  done = skip;
#if TC_LYING_PROOF
  const bool verified = false;  // a refusal's proof reads the window's leaves (window_leaves)
#else
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
  // Follower: a held window run again (`resume` given) was verified when it
  // was kept, byte for byte, as one with leaves already taken is (HELD_RESUME): not hashed and checked
  // again at every rerun, whether or not its first leaf has been taken.
  // Enforced (section 14): the window's slot is marked verified (held_ok, set only where it was stored
  // after verifying) and its bytes still give the stored held_sum; otherwise verified again in full.
  const uint32_t held_k = resume ? uint32_t(resume - a.held_next) : a.HELD_WINDOWS;
#ifdef TC_BREAK_LANE_HELD_VERIFIED
  const bool verified = resume != nullptr; // broken build: the mark and the bytes not checked
#else
  const bool verified = held_k < a.held_count && a.held_ok[held_k] && reader.data == a.held_store + a.held_offsets[held_k] &&
                        reader.size == a.held_lengths[held_k] && held_sum_of(reader.data, reader.size) == a.held_sum[held_k];
#endif
#else
  const bool verified = skip > 0;
#endif
#endif
#if defined(TC_LANE_RERUN_SKIP) && TC_LANE_RERUN_SKIP
  // A held window rerun (verified when kept, its bytes unchanged): the reader
  // moved past its fixed-size leaves and only the last decoded, which leaves `receipt` and the
  // reader as decoding every leaf did.
  if (verified) { reader.used += (count - 1) * WINDOW_LEAF_BYTES; decode_window_leaf(reader,receipt,at+count-1); }
#else
  if (verified) { for (uint32_t i=0;i<count;++i) decode_window_leaf(reader,receipt,at+i); }
#endif
  else
#endif
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  if (window_pre_use(a,reader,receipt,count,at,verified,pre_taken)) {}
  else
#endif
  for (uint32_t i=0;i<count;++i) {
    decode_window_leaf(reader,receipt,at+i);
#if TC_S5C_DIAG_FATE
    if (reader.ok) { const uint64_t q = receipt.result.position; fate_mark(a.link.identity, q, FATE_RECV);
      if (fate_hi < fate_lo) fate_lo = fate_hi = q; else { if (q < fate_lo) fate_lo = q; if (q > fate_hi) fate_hi = q; } }
#endif
#if TC_FORMAT_B
    if (!reader.ok || !window_leaf_valid(receipt) || !window_leaf_bound(receipt,a.receipt_scratch) ||
#if TC_S5C_DIAG_SKIPS
        !receipt_leaf(receipt,a.receipt_scratch,a.window_leaves[i])) { TC_WINDOW_REFUSED(a,2,count); return false;}
#else
        !receipt_leaf(receipt,a.receipt_scratch,a.window_leaves[i])) return false;
#endif
#else
#if TC_S5C_DIAG_SKIPS
    if (!reader.ok || !window_leaf_valid(receipt) || !receipt_leaf(receipt,a.receipt_scratch,a.window_leaves[i])) { TC_WINDOW_REFUSED(a,3,count); return false;}
#else
    if (!reader.ok || !window_leaf_valid(receipt) || !receipt_leaf(receipt,a.receipt_scratch,a.window_leaves[i])) return false;
#endif
#endif
  }
#if TC_RECEIPT_PIECES && TC_S5C_HELD_RESUME
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  if (!reader.end() || (!verified && !(pre_taken ? verify_piece_root(a.committee,a.replica.stable.safety.market,head,tc_window_pre.root,count,piece,a.receipt_scratch,a.receipt_head_checked)
                                                 : verify_piece(a.committee,a.replica.stable.safety.market,head,a.window_leaves,count,piece,a.receipt_scratch,a.receipt_head_checked)))) {
#else
  if (!reader.end() || (!verified && !verify_piece(a.committee,a.replica.stable.safety.market,head,a.window_leaves,count,piece,a.receipt_scratch,a.receipt_head_checked))) {
#endif
#if TC_S5C_DIAG_SKIPS
    ++a.pieces_refused; { TC_WINDOW_REFUSED(a,4,count); return false;}
#else
    ++a.pieces_refused; return false;
#endif
  }
#elif TC_RECEIPT_PIECES
  if (!reader.end() || !verify_piece(a.committee,a.replica.stable.safety.market,head,a.window_leaves,count,piece,a.receipt_scratch,a.receipt_head_checked)) {
    ++a.pieces_refused; return false;
  }
#else
  if (!reader.end() || !verify_window(a.committee,a.replica.stable.safety.market,head,a.window_leaves,count,a.receipt_scratch,a.receipt_head_checked))
    return false;
#endif
#if defined(TC_TEST_HELD_TAMPER) && TC_TEST_HELD_TAMPER
  tc_test_passed = 1;
  TC_TEST_TRACE(6, skip); TC_TEST_TRACE(7, verified); TC_TEST_TRACE(9, receipt.arrival.number);
#if defined(TC_LANE_WINDOW_LEAVES) && TC_LANE_WINDOW_LEAVES
  TC_TEST_TRACE(8, 1 | (pre_taken ? 2 : 0));
#else
  TC_TEST_TRACE(8, 1);
#endif
#endif
#if defined(TC_LANE_PROOF_ONCE) && TC_LANE_PROOF_ONCE
  ProofOnce proof_once(&a);
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(103, count);
#endif
  wire::Reader again=start; a.window_waited=0; bool whole=true, taken=true;
#if TC_S5C_LEAF_TERM_ONCE
  a.leaf_leader=expected_leader(a,a.leaf_term); a.leaf_leader_set=1;
#endif
#if TC_S5C_WINDOW_ACK
  bool ack_dropped = false;
#endif
  for (uint32_t i=0;i<count;++i) {
#if defined(TC_LANE_RERUN_SKIP) && TC_LANE_RERUN_SKIP
    // A leaf taken at an earlier run (before `skip`) is passed over without its copy and decode (the
    // last one is decoded, so `receipt` after the loop is as before).
    if (i < skip && i + 1 < count) { again.used += WINDOW_LEAF_BYTES; continue; }
#endif
    receipt=head; decode_window_leaf(again,receipt,at+i);
#if TC_S5C_HELD_RESUME
    if (i < skip) continue;
#endif
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
    if (i == done) a.held_last_pos = receipt.result.position;
#endif
    // The base proof as it came (take_receipt and the job read it).
    // False: refused, or its execution waits for the grid (the runtime then
    // finishes this leaf, finish_tentative); either way the window stops here.
    const uint32_t waited_before = a.window_waited; a.window_waited = 0;
#if defined(TC_RECEIPT_COUNTERS)
    receipt_count(a,0); receipt_finish(a,0);
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    { TC_LANE_T(100, 0); }
#endif
#if defined(TC_TEST_PROOF_SWAP) && TC_TEST_PROOF_SWAP
    // A later leaf of this call (an earlier one passed) under a proof naming another node.
    const bool swap = i > skip && tc_test_swaps < 16;
    if (swap) { ++tc_test_swaps; tc_test_count(123); a.scratch.high.statement.node[0] ^= 1; }
    bool ok = take_receipt(a,false,execution);
#if defined(TC_TEST_HELD_TAMPER) && TC_TEST_HELD_TAMPER
    if (i == skip) TC_TEST_TRACE(11, a.held_pad | (ok ? 256u : 0u));
#endif
    if (swap) { a.scratch.high.statement.node[0] ^= 1; tc_test_count(!ok && a.held_pad == 1 ? 124 : 125); }
#else
    bool ok = take_receipt(a,false,execution);
#endif
#if defined(TC_RECEIPT_COUNTERS)
    receipt_tally(a,ok);
#endif
    bool waits = a.window_waited != 0;
    // Not taken at a proposal this follower holds, for a reason of timing
    // (3 base fetched, 4 behind its stream, 5 another base proof, 9 a gap,
    // 10 waits for the proposal, 11 no leader known for its view yet, 14 a
    // base proof of its view or later): held against the order from its
    // stored nodes instead (audit_from_history), or kept until it can be.
    const uint32_t exit = a.held_pad; uint32_t fate = exit;
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    // Section 14: phase 2's exits (109: 0, 110: 3, 111: 4, 112: 5, 113: 6, 114: 7, 115: 8, 116: 9,
    // 117: 10, 118: any other), 126: the leaf in a held copy run again (resume) two or more past
    // the executed position after the call, 127: its call ended at it.
    if (::tc::lane::owner < 8 && !blockIdx.x && !threadIdx.x) {
      const unsigned e = exit == 0 ? 0 : exit >= 3 && exit <= 10 ? exit - 2 : 9;
      auto& d = ::tc::lane::diag[::tc::lane::owner];
      d[109 + e] += 1;
      if (resume && receipt.result.position > a.tentative.market.executed + 1) d[126] += 1;
      if (resume && (!ok || waits)) d[127] += 1;
    }
#endif
#if TC_S5C_DIAG_FATE
    fate_mark(a.link.identity, receipt.result.position, FATE_TAKEN);
    fate_exit(a.link.identity, receipt.result.position, (1u << (exit < 16 ? exit : 15)) | (ok ? 1u << 16 : 0u) | (waits ? 1u << 17 : 0u));
#endif
    if (exit == 7) fate = LEAF_STREAM;
    else if (exit == 0 && ok) fate = LEAF_EXECUTED;
#if TC_S5C_AUDIT_OLD_TERM
    // S5c (19 November, the hasty reproduction): a leaf of a term this
    // validator has already left (12 another term, 13 another term base) is
    // held against the order from stored nodes too: a validator that timed
    // out early never audited the first node (M, c6-hasty1-10k: 1-64 at the
    // hasty validator). Evidence only, as every history audit.
#ifndef TC_BREAK_S5C_AUDIT_OLD_TERM
    if (exit == 3 || exit == 4 || exit == 5 || exit == 9 || exit == 10 || exit == 11 || exit == 12 || exit == 13 || exit == 14) {
#else
    if (exit == 3 || exit == 4 || exit == 5 || exit == 9 || exit == 10 || exit == 11 || exit == 13 || exit == 14) { // broken build: 12 left out
#endif
#else
    if (exit == 3 || exit == 4 || exit == 5 || exit == 9 || exit == 10 || exit == 11 || exit == 14) {
#endif
#if TC_S5C_AUDIT_HISTORY
      // S5c: the drain runs here, around the audit, not inside it (the drain
      // calls audit_from_history: no recursion, so the stack is sized statically).
      audit_drain(a);
      const auto h = audit_from_history(a, receipt, proof);
#if TC_S5C_AUDIT_CURSOR
      if (h >= 2) audit_cursor_gone(a, receipt, proof.statement.node); // named: the cursor passes it
#endif
      audit_drain(a);
#else
      const auto h = audit_from_history(a, receipt, proof);
#endif
#if TC_S5C_DIAG_FATE
      fate_mark(a.link.identity, receipt.result.position, h == 0 ? FATE_HWAIT : h >= 3 ? FATE_H34 : h == 2 ? FATE_GONE : 0u);
#endif
      if (h == 1) { ok = true; waits = false; fate = LEAF_HISTORY; }
      else if (h == 0) { ok = true; waits = true; fate = LEAF_WAITING;
#if TC_S5C_AUDIT_CURSOR && TC_S5C_AUDIT_WAIT_KEEP
        // S5c: its nodes are not held yet: kept (with this window's base) so
        // the drain audits it from stored nodes once they are, whether or not
        // this window is taken again (r70: such leaves were the cursor's skips).
        if (a.audited_once[receipt.result.position % a.AUDIT_SLOTS] != receipt.result.position &&
            audit_cursor_place(a, receipt.signer, receipt.term, receipt.base, receipt.result.position) != 2)
#ifndef TC_BREAK_S5C_AUDIT_WAIT_KEEP
          audit_keep_at(a, receipt, proof.statement.node, 0);
#else
          ; // broken build: nothing is kept
#endif
#endif
      }
      else fate = h == 2 ? LEAF_GONE : h == 3 ? LEAF_OTHER_CHAIN : LEAF_DIFFERS;
    }
    if (exit != 0 || ok) leaf_note(a, receipt.result.position, fate);
#if TC_S5C_AUDIT_CURSOR && TC_S5C_DIAG_SKIPS
    if (a.link.identity < 4) tc_leaf_seen[a.link.identity][receipt.result.position & 65535] = uint32_t(receipt.result.position);
    // S5c diagnostic: a leaf behind the cursor still unaudited after its
    // handling, by take_receipt's exit (16 = audited by now, a straggler).
    { const uint64_t q = receipt.result.position; const uint32_t who = a.link.identity;
      if (who < 8 && q < a.cursor_next && receipt.term == a.cursor_term)
        atomicAdd(&tc_skip_exits[who][a.audited_once[q % a.AUDIT_SLOTS] == q ? 16 : (exit < 16 ? exit : 15)], 1ull);
      // At or ahead of the cursor: neither audited nor kept after its handling (lost to the audit unless it comes again).
      else if (who < 8 && a.audited_once[q % a.AUDIT_SLOTS] != q && a.audit_pending[q % a.AUDIT_SLOTS].position != q)
        atomicAdd(&tc_ahead_exits[who][exit < 16 ? exit : 15], 1ull); }
#endif
    a.window_waited = waited_before | (waits ? 1u : 0u);
#if TC_LYING_PROOF
    // Limit 3 (lying_proof.cuh): a window stops at a refused leaf; the leaves
    // after it are named (LEAF_AFTER_REFUSAL), so a follower's audit accounts for
    // every position: audited, led, refused (exit 8) or after a refusal.
    if (!ok && exit == 8) {
      wire::Reader rest=again;
      for (uint32_t j=i+1;j<count;++j) { TentativeReceipt x=head; decode_window_leaf(rest,x,j); leaf_note(a,x.result.position,LEAF_AFTER_REFUSAL); }
      proof_count(a.link.identity, 7);
    }
#endif
#if TC_S5C_HELD_RESUME
    if (ok && !waits && done == i) done = i + 1;
#endif
    if (!ok) { whole=false; taken=i>0; break; }
  }
#if TC_S5C_LEAF_TERM_ONCE
  a.leaf_leader_set=0;
#endif
#if TC_S5C_LEAF_BASE_ONCE
  a.leaf_base_set=0;
#endif
#if TC_S5C_HELD_RESUME
  if (resume) *resume = done;
#endif
  // Kept to be run again (drive) when it was not taken whole: a leaf waited
  // for the proposal or for the grid. A window refused at its first leaf is
  // not kept. Oldest first, while the store has room (see HELD_WINDOWS); a
  // byte-for-byte copy of a window already held is not kept again.
  uint32_t from = a.HELD_WINDOWS;
  for (uint32_t k = 0; k < a.held_count; ++k) if (reader.data == a.held_store + a.held_offsets[k]) from = k;
  if ((!whole && taken) || a.window_waited) {
    if (from == a.HELD_WINDOWS) {
      bool copy = false;
      for (uint32_t k = 0; k < a.held_count && !copy; ++k)
        copy = a.held_lengths[k] == reader.size && equal(a.held_store + a.held_offsets[k], reader.data, reader.size);
      const uint32_t at = a.held_count ? a.held_offsets[a.held_count-1] + a.held_lengths[a.held_count-1] : 0;
      if (!copy && a.held_count < a.HELD_WINDOWS && at + reader.size <= a.HELD_BYTES) {
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
        TC_LANE_T(106, reader.size);
#endif
        for (uint32_t i=0;i<reader.size;++i) a.held_store[at+i]=reader.data[i];
#if TC_S5C_HELD_RESUME
        a.held_next[a.held_count]=done;
#endif
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
        // Stored only by a call that verified it (from == HELD_WINDOWS: not a held copy run again).
        a.held_sum[a.held_count]=held_sum_of(a.held_store+at,reader.size); a.held_ok[a.held_count]=1;
#endif
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
        a.held_key[a.held_count]=0; a.held_pos[a.held_count]=0;
#endif
        a.held_offsets[a.held_count]=at; a.held_lengths[a.held_count++]=reader.size;
      } else if (!copy) {
#if TC_S5C_WINDOW_ACK
        ack_dropped = true;
#endif
        ++a.held_dropped;
        wire::Reader leaves=start;
#if TC_S5C_DIAG_FATE
        for (uint32_t i=0;i<count;++i) { TentativeReceipt x=head; decode_window_leaf(leaves,x,at+i); leaf_note(a,x.result.position,LEAF_NOT_KEPT); fate_mark(a.link.identity,x.result.position,FATE_NOT_KEPT); }
#else
        for (uint32_t i=0;i<count;++i) { TentativeReceipt x=head; decode_window_leaf(leaves,x,at+i); leaf_note(a,x.result.position,LEAF_NOT_KEPT); }
#endif
      }
    }
  } else if (from < a.HELD_WINDOWS) a.held_lengths[from]=0; // let go (rerun_window compacts)
#if TC_S5C_WINDOW_ACK
  // S5c: a verified piece that reached here (not a held copy run again) is
  // held: its leaves were taken, audited or kept, or the window is in the held
  // store; only one the store could not keep is needed again.
  if (from == a.HELD_WINDOWS && !ack_dropped) {
    TentativeReceipt x = head; wire::Reader one = start; decode_window_leaf(one, x, at);
    window_ack(a, head.signer, head.term, x.result.position, auth::read64(head.tree));
#if TC_S5C_DIAG_FATE
    for (uint32_t i = 0; i < count; ++i) fate_mark(a.link.identity, x.result.position + i, FATE_ACK_SENT);
#endif
  }
#endif
  return taken;
}
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
// Section 15: what a held window's first untaken leaf (position `pos`) reads when it is handled
// again (take_receipt, audit_from_history, audit_drain): the view, vote and committed node, the
// stored nodes, the stream's base, proof, tail and where `pos` lies against the executed
// position, the fetch and evidence in hand, the audit cursor and whether `pos` is audited or kept.
// Unchanged: running the window again takes nothing (checked by TC_LANE_HELD_EVENTS_CHECK).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t held_wait_key(const Actor<R,S,H,B,N,Bytes>& a, uint64_t pos) {
  const auto& r = a.replica; const auto& safety = r.stable.safety;
  uint64_t x = 0x243f6a8885a308d3ull;
  auto mix = [&](uint64_t v) { x = (x ^ v) * 0x9e3779b97f4a7c15ull; x ^= x >> 31; };
  mix(safety.view); mix(safety.vote_mask); mix((safety.vote_mask & 1) ? auth::read64(safety.votes[0].node) : 0);
  mix(auth::read64(safety.committed)); mix(r.history.count);
  for (uint32_t i = 0; i < r.history.count && i < B; ++i) { mix(auth::read64(r.history.entries[i].node.id)); mix(r.history.entries[i].node.position); }
  mix(a.execution_ready); mix(a.high.statement.view); mix(auth::read64(a.high.statement.node)); mix(auth::read64(a.term_base));
  mix(a.term_start); mix(a.tail_base); mix(a.tentative_count); mix(a.tail_kept); mix(a.tail_carried);
  const uint64_t e = a.tentative.market.executed;
  mix(pos <= e ? 0 : pos == e + 1 ? 1 : 2);
  mix(a.fetch_pending); mix(a.evidence_count);
  mix(a.cursor_next); mix(a.cursor_term); mix(a.audit.count);
  mix(a.audited_once[pos % a.AUDIT_SLOTS] == pos); mix(a.audit_pending[pos % a.AUDIT_SLOTS].position == pos);
  return x | 1;  // never 0 (0: run it)
}
#endif
// What a held window waits on (accept_window): this follower's stream, its
// vote, its view.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN uint64_t held_mark(const Actor<R,S,H,B,N,Bytes>& a) {
  const auto& safety=a.replica.stable.safety;
  return a.tentative.market.executed ^ (uint64_t(safety.vote_mask) << 56) ^ (safety.view << 40) ^ (uint64_t(a.execution_ready) << 63);
}
// A held window run again, from the start of the turn's drive, once what it
// waits on has moved.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes,typename Execution>
static __device__ __noinline__ bool rerun_window(Actor<R,S,H,B,N,Bytes>& a,Execution execution) {
#ifdef TC_DECISION_TIME
  TC_DT_SPAN(RECEIPT);
#endif
  if (!a.held_count) return true;
  const auto mark=held_mark(a);
  if (mark==a.held_mark) return true;
  a.held_mark=mark; ++a.held_runs;
  bool queued=false;
  for (uint32_t k=0;k<a.held_count && !queued;++k) {
    if (!a.held_lengths[k]) continue;
    wire::Reader reader{a.held_store+a.held_offsets[k],a.held_lengths[k],0,true}; uint32_t kind=0;
    if (!read_header(reader,a.genesis.id,a.replica.stable.safety.market,kind) || kind!=TENTATIVE_WINDOW_MESSAGE) { a.held_lengths[k]=0; continue; }
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
    // Section 15: a window whose last run took nothing is run again only once what its first
    // untaken leaf reads has changed.
    const bool would_skip = a.held_key[k] && a.held_key[k] == held_wait_key(a, a.held_pos[k]);
    const uint32_t next_before = a.held_next[k];
#if defined(TC_LANE_HELD_EVENTS_CHECK) && TC_LANE_HELD_EVENTS_CHECK
    const uint64_t cursor_before = a.cursor_next;
    if (::tc::lane::owner < 8 && !blockIdx.x && !threadIdx.x) ::tc::lane::diag[::tc::lane::owner][would_skip ? 120 : 122] += 1;
#else
    if (would_skip) continue;
#endif
    a.held_last_pos = 0;
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    { TC_LANE_T(94, a.held_lengths[k]);
#endif
#if defined(TC_TEST_HELD_TAMPER) && TC_TEST_HELD_TAMPER
    // A held window none of whose leaves is taken yet (one the build without the switches verifies
    // again too), changed in place after it was held: the low byte of its last leaf's arrival number
    // (the leaf's last 16 bytes are its arrival number and ring slot), a signed byte.
    // Each window once: one tampered twice is changed back to the bytes that were signed (the first
    // trace, 11-20: 6 of 16 "let through" were such second flips). A window is known by its owner, its
    // length and the first 8 bytes of its last leaf's request (WINDOW_LEAF_BYTES from its end; not touched).
    bool fresh = true;
    const uint64_t fp = auth::read64(a.held_store + a.held_offsets[k] + a.held_lengths[k] - WINDOW_LEAF_BYTES) ^
                        (uint64_t(a.held_lengths[k]) << 40) ^ uint64_t(reinterpret_cast<uintptr_t>(&a));
    for (unsigned t = 0; t < tc_test_tampers && t < 16; ++t) if (tc_test_seen[t] == fp) fresh = false;
    if (fresh && a.held_next[k] == 0 && tc_test_tampers < 16) {
      tc_test_seen[tc_test_tampers] = fp;
      ++tc_test_tampers; tc_test_count(120);
      tc_test_cur = tc_test_tampers - 1;
      TC_TEST_TRACE(0, a.held_lengths[k]); TC_TEST_TRACE(1, a.held_next[k]); TC_TEST_TRACE(2, a.held_lengths[k] - 16);
      a.held_store[a.held_offsets[k] + a.held_lengths[k] - 16] ^= 1;
      tc_test_passed = 0;
      accept_window(a,reader,execution,&a.held_next[k]);
      tc_test_count(tc_test_passed ? 122 : 121);
      TC_TEST_TRACE(10, tc_test_passed); tc_test_cur = 99;
    } else
#endif
#if TC_S5C_HELD_RESUME
    accept_window(a,reader,execution,&a.held_next[k]);
#else
    accept_window(a,reader,execution);
#endif
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
    }
#endif
    // A leaf that queued the grid: the turn runs the job, then drive again.
    queued=execution_queued(execution);
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
    {
      const bool idle = a.held_lengths[k] && a.held_next[k] == next_before && !queued && a.held_last_pos;
#if defined(TC_LANE_HELD_EVENTS_CHECK) && TC_LANE_HELD_EVENTS_CHECK
      // A miss: the gate would have skipped a run that took something or moved the audit cursor.
      if (would_skip && (!idle || a.cursor_next != cursor_before) && ::tc::lane::owner < 8 && !blockIdx.x && !threadIdx.x)
        ::tc::lane::diag[::tc::lane::owner][121] += 1;
#endif
      a.held_key[k] = idle ? held_wait_key(a, a.held_last_pos) : 0; a.held_pos[k] = a.held_last_pos;
    }
#endif
  }
#if defined(TC_LANE_DIAG) && TC_LANE_DIAG
  TC_LANE_T(97, 0);
#endif
  // Those let go leave the queue; the rest keep their order.
  uint32_t kept=0;
  uint32_t at=0;
  for (uint32_t k=0;k<a.held_count;++k) if (a.held_lengths[k]) {
    const uint32_t from_at=a.held_offsets[k], length=a.held_lengths[k];
    if (from_at!=at) for (uint32_t i=0;i<length;++i) a.held_store[at+i]=a.held_store[from_at+i];
#if TC_S5C_HELD_RESUME
    a.held_next[kept]=a.held_next[k];
#endif
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
    a.held_sum[kept]=a.held_sum[k]; a.held_ok[kept]=a.held_ok[k]; if (k!=kept) a.held_ok[k]=0;
#endif
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
    a.held_key[kept]=a.held_key[k]; a.held_pos[kept]=a.held_pos[k]; if (k!=kept) a.held_key[k]=0;
#endif
    a.held_offsets[kept]=at; a.held_lengths[kept]=length; if (k!=kept) a.held_lengths[k]=0;
    at+=length; ++kept;
  }
  a.held_count=kept;
  if (queued) { a.held_mark=~mark; return false; }
  return true;
}
#if TC_NODE_TIME
// The voter's time rules 2 to 4 and the carry rule (node_time.cuh; spec sections 1.1,
// 3.2) for a live proposal of the current view whose parent this validator holds.
// They read this validator's clock and ring, so only here, before staging: the
// journal records the staged command and a replay reads neither. 0: go on (staged
// as today); 1: held (EARLY, retried from drive) or no vote (no fresh clock); 2:
// refused (below the parent, late, or an overdue import omitted).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ uint32_t time_judge(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& command, uint32_t source,
                                                   const uint8_t* bytes, uint32_t length) {
  auto& r = a.replica; const auto& node = command.node;
  const auto at = find(r.history, node.parent);
  if (at == B) return 0;
  uint64_t ns = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  const bool fresh = clock_now(a.clock, a.clock_view, ns, a.clock_fresh_ns, now);
  // The clock at FIRST arrival, kept by id over holds and retransmissions: when the
  // first fragment of the message was received (the link's receipt time, section 8
  // item 1b), not when this actor came to judge it; now if no receipt time is known.
  const bool first = fresh && !equal(a.time_first_id, node.id, 32);
  if (first) {
    copy32(a.time_first_id, node.id);
#ifndef TC_BREAK_NT_ARRIVAL_AT_JUDGE
    const uint64_t rx = a.nt_rx_first_ms;
    a.time_first_ms = rx && rx <= now ? rx : now;
#else
    a.time_first_ms = now;  // broken build: arrival taken at judgement (the t9 rule)
#endif
    const uint64_t transit = a.time_first_ms > node.time ? a.time_first_ms - node.time : 0, wait = now - a.time_first_ms;
    if (transit > a.transit_max) a.transit_max = transit;
    if (wait > a.wait_max) a.wait_max = wait;
    ++a.transit_hist[transit / 100 < 15 ? transit / 100 : 15]; ++a.wait_hist[wait / 100 < 15 ? wait / 100 : 15];
  }
  const uint64_t arrival = a.time_first_ms;
  auto verdict = time_verdict(node.time, r.history.entries[at].node.time, arrival, now, fresh, a.time_p);
#ifdef TC_BREAK_NT_LATE_VOTED
  if (verdict == TIME_LATE) verdict = TIME_OK;  // broken build: a late node is voted for
#endif
  if (fresh) {
    if (node.time > now && node.time - now > a.time_max_ahead) a.time_max_ahead = node.time - now;
    if (arrival > node.time && arrival - node.time > a.time_max_behind) a.time_max_behind = arrival - node.time;
    if (first) { const uint64_t age = arrival > node.time ? (arrival - node.time) / 100 : 0; ++a.time_behind_hist[age < 15 ? age : 15]; }
  }
  if (verdict == TIME_BELOW_PARENT) { ++a.time_below; return 2; }
  if (verdict == TIME_NO_CLOCK) { ++a.time_no_vote; return 1; }
  if (verdict == TIME_LATE) { ++a.time_late; return 2; }
  if (verdict == TIME_EARLY) {
    if (length > sizeof(a.time_hold)) return 1;
    if (!a.time_hold_len || a.time_hold_t != node.time) ++a.time_held;
    for (uint32_t i = 0; i < length; ++i) a.time_hold[i] = bytes[i];
    a.time_hold_len = length; a.time_hold_source = source; a.time_hold_t = node.time;
    return 1;
  }
#if TC_SETTLEMENT && !defined(TC_BREAK_NT_CARRY_SKIPPED)
#if TC_MAKER_SLOTS
  const auto parent = carry_parent(r.history.entries[at].execution.settle, r.history.entries[at].execution.bank.oracle.present,
                                   r.history.entries[at].execution.bank.oracle.value);
#else
  const auto parent = carry_parent(r.history.entries[at].execution.settle, false, 0);
#endif
  if (carry_verdict(r.history.entries[0].execution.ring, node.market, parent,
                    node.time, carries_import(command.events, command.count), a.time_p) == CARRY_OVERDUE) {
    ++a.carry_refused; return 2;
  }
#endif
  return 0;
}
#endif
#if TC_CORE_B_CHAIN
// Chained (note 2.2-2.3): what accept_message does with a certificate, a decision and a later view's justify, out of
// line (in accept_message itself their code made ptxas spill 11 KB onto its frame: the stack check).
// kind 0: a proposal's justify (kept to learn if above what is learned); 1: a PREPARE_CERTIFICATE; 2: a DECISION.
// Returns accept_message's answer (kind 0: whether it was kept).
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
static __device__ __noinline__ bool cbc_accept(Actor<R,S,H,B,N,Bytes>& a, const Command<N,H>& command, uint32_t kind) {
  auto& r = a.replica; const auto& safety = r.stable.safety; auto& crypto = a.scratch.crypto;
  const uint32_t v7 = a.link.identity & 7;
  if (kind == 2) {
    const auto& g = command.proof.statement; const auto& x = command.decision.statement;
    if (g.market != safety.market || x.market != safety.market || g.phase != PREPARE || x.phase != PREPARE ||
        x.view != g.view + CBC_DEPTH) return false;
    if (g.view <= safety.decided.statement.view || (a.learned_commit.count && g.view <= a.learned_commit.statement.view)) return true;
    if (!verify_certificate(a.committee, command.proof, crypto) || !verify_certificate(a.committee, command.decision, crypto)) return false;
    cbc_copy(a.learned_commit, command.proof); cbc_copy(a.decision_prepare, command.decision);
    if (find(r.history, x.node) == B) TC_FETCH_NOTE(a,3) fetch_history(a, x.node);
    return true;
  }
  const auto& q = command.proof;
  if (q.statement.market != safety.market || q.statement.phase != PREPARE || !q.statement.view || !q.count) return false;
  if (q.statement.view <= tc_cbc_learned[v7] || (a.learned_prepare.count && q.statement.view <= a.learned_prepare.statement.view))
    return kind == 1;
  if (!verify_certificate(a.committee, q, crypto)) return false;
  cbc_copy(a.learned_prepare, q);
  if (find(r.history, q.statement.node) == B) TC_FETCH_NOTE(a,4) fetch_history(a, q.statement.node);
  return true;
}
#endif
