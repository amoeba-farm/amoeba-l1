// Message slots (ActorSlot), errors, the batch-path and Core B hooks, the pool's Intake entry and the
// Actor struct (everything one validator holds), with the pool helpers that follow it.
// Part of actor.cuh (an exact slice of the former single file); included only from there.
// A validator actor owns only its own secret key, execution, journal and queues.
// No actor function takes another validator's state or private key. The GPU
// virtual NIC, separately, may access packet queues to model delivery/loss.
enum ActorSlot : uint32_t {
  SLOT_NEW_VIEW, SLOT_PROPOSAL, SLOT_PREPARE_VOTE, SLOT_PRECOMMIT_VOTE,
  SLOT_COMMIT_VOTE, SLOT_TIMEOUT_VOTE, SLOT_PREPARE_QC, SLOT_PRECOMMIT_QC,
  SLOT_DECISION, SLOT_TIMEOUT_QC, SLOT_FETCH, SLOT_HISTORY, SLOT_CHECKPOINT,
  // This validator's restart report, and its FALLBACK record for the client.
  SLOT_RESTART, SLOT_FALLBACK,
  // A halt's evidence, forwarded: one checkpoint a slot.
  SLOT_EVIDENCE,
  // The journal request of a catch-up (one message to every peer).
  SLOT_JOURNAL = SLOT_EVIDENCE + 8,
#if TC_CB_AVAIL_REPLAY
  SLOT_AVAIL_REQUEST, SLOT_AVAIL_RESPONSE,
  SLOT_AVAIL_PUBLICATION = SLOT_AVAIL_RESPONSE + 4,
  SLOT_AVAIL_LAST = SLOT_AVAIL_PUBLICATION + 3,
#endif
#if TC_CB_DATA_PREVIEW
  SLOT_DATA_PREVIEW,
#endif
#if TC_S5C_WINDOW_ACK
  // S5c: this follower's WINDOW_HELD message (window_ack).
  SLOT_WINDOW_ACK,
#endif
#if TC_CB_CHAIN_CLIENT_PROOFS
  SLOT_CHAIN_CLIENT,
#if TC_CB_CHAIN_RECEIPT_VOTES
  SLOT_CHAIN_ROLLING = SLOT_CHAIN_CLIENT + 8,
  SLOT_TENTATIVE = SLOT_CHAIN_ROLLING + 8, ACTOR_SLOTS
#else
  SLOT_TENTATIVE = SLOT_CHAIN_CLIENT + 8, ACTOR_SLOTS
#endif
#else
  SLOT_TENTATIVE, ACTOR_SLOTS
#endif
};
enum ActorError : uint32_t { ACTOR_OK, ACTOR_MEMORY, ACTOR_ENCODING, ACTOR_SIGNING, ACTOR_STATE };
#if TC_DIAG_FAIL_SITE
// Diagnostic build only (hasty-crash record, 18 November): each ACTOR_STATE set
// in this file prints its line, the validator and its view. Read-only.
template<typename A> __device__ __noinline__ ActorError tc_diag_fail(const A& a, int line) {
  printf("TC_FAIL line %d validator %u view %llu\n", line, (unsigned)a.link.identity,
         (unsigned long long)a.replica.stable.safety.view);
  return ActorError(4);
}
#define ACTOR_STATE tc_diag_fail(a, __LINE__)
#endif
#if TC_S5A_WINDOW
// Outputs from..taken-1 of a window, applied to a.tentative (which is at
// output `from`) on the scalar path, as the job applied them; a different
// admission or position is a fault (the job and the stream disagree).
template<typename A> __device__ __noinline__ void lazy_replay(A& a, const auth::Request* requests, const uint64_t* positions,
                                                              const uint32_t* admissions, uint32_t from, uint32_t taken) {
  const uint32_t i = a.link.identity;
  for (uint32_t k = from; k < taken; ++k) {
    auth::Result result;
    const auto admitted = auth::apply(a.tentative, a.genesis, requests[k].bytes, requests[k].length, result, a.scratch.auth);
    if (uint32_t(admitted) != admissions[k] || a.tentative.market.executed != positions[k]) {
      if (i < 8) ++lazy_counts[i][3];
      a.error = ACTOR_STATE;
    }
    if (i < 8) ++lazy_counts[i][2];
  }
  a.tentative_root_known = 0;
}
// The leader took output taken-1 of a window of `count` (TentativeJob::apply).
template<typename A, typename S> TC_FN void lazy_window_take(A& a, const S& end, const auth::Request* requests,
    const uint64_t* positions, const uint32_t* admissions, uint32_t taken, uint32_t count) {
  const uint32_t i = a.link.identity;
  if (i >= 8) { // no record: the stream is materialized at once
    if (taken == count) a.tentative = end; else lazy_replay(a, requests, positions, admissions, taken - 1, taken);
    return;
  }
  auto& w = lazy_window[i];
  const uint32_t from = w.taken && w.requests == requests ? w.from : taken - 1;
#if defined(TC_BREAK_S5A_WINDOW_UNHELD)
  // Broken build: the window's end state is never held; the stream stays where the record began.
  if (taken == count) { (void)end; w.taken = 0; ++lazy_counts[i][0]; return; }
#else
  if (taken == count) { w.taken = 0; lazy_tentative[i] = &end; ++lazy_counts[i][0]; return; }
#endif
  w.requests = requests; w.positions = positions; w.admissions = admissions; w.from = from; w.taken = taken; w.count = count;
}
#endif
#if TC_CORE_B
// Core B: history entries hold no state; what read the committed node's state reads the one decided state.
#define TC_CB_STATE(a, e) ((a).stream_candidate)
#define TC_CB_COUNT(n) (1u)
#else
#define TC_CB_STATE(a, e) e
#define TC_CB_COUNT(n) n
#endif
#if TC_BATCH_PATH
// The batch path (batch_intake.cuh, included at the end of this file): drive's step, the pool's reset,
// and (S2) actor_settle's note.
namespace batch {
#if defined(TC_BATCH_MAX)
constexpr uint32_t MAX = TC_BATCH_MAX;
#elif defined(TC_HISTORY)
constexpr uint32_t MAX = TC_HISTORY;  // storage for one batch: a window's worth (a buffer size, not a rule)
#else
constexpr uint32_t MAX = 32;
#endif
constexpr uint32_t IDS = 8;             // validator identities with a batch input
#if TC_BATCH_EXEC
__device__ unsigned long long tc_exec_counts[IDS][4];  // windows taken whole, events so; proposals with grid leaves, leaves used
// The proposal's body leaves (command_fragments.cuh request_leaf), made by the window job for each event it wrote,
// at its stream position. Valid for positions [0, tc_exec_valid) of the stream based at tc_exec_serial (format B's
// tentative_serial): windows taken whole from position 0 on, contiguous; an event appended the usual way cuts it.
#if !TC_CB_SLIM_LIVE_SINK
__device__ uint8_t tc_exec_leaves[IDS][MAX][32];
#endif
__device__ uint32_t tc_exec_valid[IDS];
__device__ uint64_t tc_exec_serial[IDS];
#endif
template<typename A> __device__ __noinline__ bool step(A& a);
template<typename A> __device__ void cleared(A& a);
#if TC_JOBS_BESIDE
template<typename A> __device__ __noinline__ bool beside_mine(const A& a);  // a job of this validator out beside the lease
#endif
#if TC_BATCH_RECEIPTS
template<typename A> __device__ __noinline__ void receipts_queue(A& a, uint64_t position, uint32_t count, uint64_t view);
#endif
#if TC_BATCH_POOL
template<typename A, typename State, typename Hist> __device__ __noinline__ void settle_note(A& a, const State& state, const Hist& history);
template<typename A> struct NoteOf;
template<typename A> __device__ typename NoteOf<A>::T& note_of(const A& a);
#endif
#if TC_BATCH_WIRE
// S3 (batch_wire.cuh): the tentative events' arrival numbers, the leader's plan of reference parts, a
// follower's reference parts and the held message of a node whose runs are being copied.
constexpr uint32_t FRAG_REF_KIND = 66;
constexpr uint64_t NO_NUMBER_ = UINT64_MAX;
template<typename A> __device__ void wire_num(const A& a, uint32_t index, uint64_t number);
template<typename A> __device__ void wire_num_shift(const A& a, uint32_t dropped, uint32_t count);
template<typename A> __device__ void wire_num_clear(const A& a, uint32_t from, uint32_t to);
template<typename A, typename C> __device__ __noinline__ void wire_plan_node(A& a, const C& command);
template<typename A, typename C, typename Scratch> __device__ __noinline__ bool wire_plan(A& a, const C& c, Scratch& s);
template<typename A> __device__ bool wire_part_ref(const A& a, uint32_t k);
template<typename A, typename C, typename Scratch>
__device__ __noinline__ void encode_ref(wire::Writer& w, A& a, const C& c, const Scratch& s, uint32_t k);
template<typename A> __device__ void wire_part_sent(const A& a, uint32_t k, uint32_t bytes, uint32_t orders, bool wired);
template<typename A>
__device__ __noinline__ uint32_t feed_ref(A& a, uint32_t source, const uint8_t* p, uint32_t len, const uint8_t* msg, uint32_t length);
template<typename A> __device__ bool wire_copies_pending(const A& a, uint32_t source);
template<typename A> __device__ void wire_hold(A& a, uint32_t source, const uint8_t* bytes, uint32_t length);
template<typename A> __device__ bool wire_refeed(A& a, uint32_t& source, const uint8_t*& bytes, uint32_t& length);
enum LeadCopy : uint32_t;
#if TC_CB_DATA_PREVIEW
constexpr uint32_t DATA_PREVIEW_KIND_ = 79;
template<typename A> __device__ __noinline__ bool preview_take(A& a, uint32_t source, const uint8_t* bytes, uint32_t length);
#endif
template<typename A, typename C> __device__ __noinline__ uint32_t lead_copy(A& a, C& command, uint64_t view);
constexpr uint32_t LC_QUEUED_ = 1, LC_REFUSED_ = 2;
#if TC_BATCH_RECEIPTS
constexpr uint32_t RROOT_KIND_ = 67;
template<typename A> __device__ void wire_emitted(A& a, uint64_t position, uint32_t parts);
template<typename A> __device__ __noinline__ bool rroot_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
#endif
#endif
}
#if TC_CORE_B
// Core B (core_b.cuh, included at the end of batch_wire.cuh; docs/consensus.md): the hooks this file calls.
namespace coreb {
enum Gate : uint32_t; enum Propose : uint32_t;
#if TC_CORE_B_CHAIN
template<typename A> __device__ void chain_vote_note(A& a, const Node& node);
#endif
constexpr uint32_t G_PASS_ = 0, G_HELD_ = 1, P_QUEUED_ = 1, P_READY_ = 2, RVOTE_KIND_ = 68, RCERT_ASK_KIND_ = 74, RCERT_KIND_ = 75;
template<typename A> __device__ void seed(A& a);
template<typename A> __device__ void lane_cleared(A& a);
template<typename A> __device__ void enqueue_committed(A& a);
#if TC_CB_CHAIN_CLIENT_PROOFS
template<typename A> __device__ __noinline__ void chain_client_publish(A& a, const uint8_t previous[32]);
#endif
template<typename A, typename C>
__device__ uint32_t follow_gate(A& a, const C& command, uint32_t source, const uint8_t* bytes, uint32_t length);
template<typename A> __device__ bool refeed(A& a, uint32_t& source, const uint8_t*& bytes, uint32_t& length);
template<typename A, typename C> __device__ uint32_t propose(A& a, C& command, uint64_t view, const Node& parent,
                                                            bool prepare_only = false);
#if TC_CORE_B_CHAIN && TC_CB_PREPARE_AHEAD
template<typename A> TC_FN void lead_retire(A& a, uint64_t view);
#if TC_CB_PREPARE_BEFORE_QC
template<typename A, typename C> __device__ void prepare_during_vote(A& a, C& command, uint64_t view, const Node& parent);
#endif
#endif
template<typename A, typename C> __device__ void lead_note(A& a, const C& command);
#if TC_CB_BATCH_LATENCY
__device__ __noinline__ void latency_published(uint32_t v, const Node& node, uint32_t parts);
__device__ __noinline__ void latency_proposal(uint32_t v, const Node& node, uint32_t orders);
__device__ __noinline__ void latency_quorum(uint32_t v, const Statement& statement);
#endif
template<typename A> __device__ bool exec_queue(A& a);
template<typename A> __device__ void exec_finish(A& a);
template<typename A> __device__ void exec_take(A& a);
template<typename A> __device__ void order_finish(A& a);
TC_FN void order_abandon(uint32_t v);
TC_FN void exec_abandon(uint32_t v);
template<typename A> __device__ void rvote_send(A& a);
#if TC_CB_CHAIN_RECEIPT_VOTES
template<typename A> __device__ void rolling_vote_drive(A& a);
#endif
template<typename A> __device__ bool rvote_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
#if TC_CORE_B_AVAIL
constexpr uint32_t AVAIL_KIND_ = 71;
template<typename A> __device__ uint32_t avail_drive(A& a);
template<typename A> __device__ bool avail_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
#if TC_CB_AVAIL_REPLAY
constexpr uint32_t AVAIL_REPLAY_KIND_ = 77;
template<typename A> __device__ bool avail_replay_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
#endif
#endif
template<typename A> __device__ void rcert_ask(A& a);
template<typename A> __device__ bool rcert_ask_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
template<typename A> __device__ bool rcert_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
template<typename A> __device__ void ring_sets(A& a);
template<typename A> __device__ void timeline_tick(A& a);
TC_FN void verified_put(uint32_t v, uint64_t at, const uint8_t key[32]);  // core_b_exec.cuh (P2): intake's verified key at a ring position
#if TC_CORE_B_CATCHUP
// Core B's catch-up (core_b_catchup.cuh, included by runtime.cu after core_b_result.cuh).
constexpr uint32_t CBC_ASK_KIND_ = 69, CBC_HEADS_KIND_ = 70;
template<typename A> __device__ void cbc_start(A& a);
#if TC_CORE_B_CHAIN
template<typename A> __device__ void cbc3_walk_declined(A& a);  // CHAIN3: a counter, core_b_catchup.cuh
#endif
template<typename A, typename Admission> __device__ __noinline__ bool cbc_drive(A& a, Admission admission);
template<typename A> __device__ __noinline__ void cbc_archive(A& a);
template<typename A> __device__ __noinline__ bool cbc_ask_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
template<typename A> __device__ __noinline__ bool cbc_heads_take(A& a, uint32_t source, const uint8_t* p, uint32_t len);
template<typename A> __device__ void cbc_vote_sent(A& a);
template<typename A> __device__ void cbc_ring_sets(A& a);
template<typename A> __device__ bool cbc_queue(A& a);
template<typename A> __device__ bool cbc_serve_queue(A& a);
template<typename A> __device__ void cbc_copy_finish(A& a);
template<typename A> __device__ void cbc_gather_finish(A& a);
TC_FN void cbc_copy_abandon(uint32_t v);
TC_FN void cbc_gather_abandon(uint32_t v);
template<typename A> __device__ void cbc_send(A& a);
#endif
}
#endif
#endif
// How many leader windows of requests a validator's pool holds.
// Requests leave the pool only when
// the node that ran them is committed, so with a pool of one window the next
// window's requests could not be taken in while the last was voted: windows
// alternated, two of them adding up to one (4 and 28 under load). With two,
// a whole window waits pooled while the previous one is decided. A storage
// size, not a trading limit: a full pool defers a request (resource
// deferral), which its sender retransmits, as before.
constexpr uint32_t POOL_WINDOWS = TC_POOL_WINDOWS;  // tc.cuh: 2, the chained builds 5 (core-b-chained note 16.3)
// A request a validator's turn took in and has not yet checked or pooled
// (batched intake: intake_request, intake_flush): the request, which peer sent
// it, and where its frame sat in the receive ring (Endpoint::ready_sequence,
// the slot its arrival entry records).
struct Intake {
  auth::Request request;
  uint32_t source, pad;
  uint64_t sequence, pad2;
#if TC_S5C_REQUEST_SEEN
  // S5c: the transport id of the message that brought it (has_id: not a bundle's part).
  uint8_t msg_id[32];
  uint32_t has_id, id_pad[3];
#endif
};
static_assert(sizeof(Intake) % 16 == 0, "an intake entry is a multiple of 16 bytes");
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes>
struct Actor {
#if TC_BATCH_PATH
  static constexpr uint32_t ROOTS_ = R, SESSIONS_ = S, BRANCHES_ = B, N_ = N;  // the batch path's templates (no layout)
#endif
  // A 57,600-byte prefix (key plus 32 layout bytes) preserves every existing
  // offset modulo 64, the alignment already required by the GPUNetIO queues.
  // In particular nvcc's 16-byte copies further down this actor stay aligned.
  // Owned by this validator, initialized once and read-only during signing.
  alignas(64) crypto::falcon::ExpandedKey expanded_key;
  uint8_t expanded_key_padding[32];
  Replica<R,S,H,B,N,Bytes> replica;
  auth::Genesis<R> genesis;
  Committee<N> committee;
  uint8_t private_key[crypto::falcon::PRIVATE_BYTES];
  // The hot key this validator's root granted (hot_key.cuh): it signs the
  // validator's receipts (format 3) and, with HOT_VOTES granted, its votes.
  // Derived again from private_key at start (actor_init), or by actor_adopt
  // when the committee's grants arrive later; never leaves the device.
  HotKey hot;
  // N validators and one independently scheduled test/client endpoint.
  // Slots: the protocol's, H window slots, one a destination (fetch and
  // catch-up answers), and last the bundle slot (peer_transport.cuh: windows
  // waiting for the same followers go out in one bundle).
#if TC_PROPOSAL_FRAGMENTS
  // S5b B: after the bundle slot, frags_for<H>() fragment slots for the
  // proposal (group 0) and for each destination's answer (group 1 + source).
  static constexpr uint32_t FRAG_BASE = ACTOR_SLOTS + H + N + 2, FRAG_SLOTS = frags_for<H>();
  transport::Endpoint<N+1,Bytes,ACTOR_SLOTS+H+N+2+(N+2)*frags_for<H>()> link;
#else
  transport::Endpoint<N+1,Bytes,ACTOR_SLOTS+H+N+2> link;
#endif
  ReplicaScratch<N,H,Bytes> scratch;
  Command<N,H> evidence[B], pending_evidence;
  uint32_t evidence_count, evidence_pending;
  // Signed proposals of committed nodes that have left the history tree, most
  // recent B of them, so a peer that fell behind can still fetch its way up.
  Command<N,H> settled[B];
  uint32_t settled_count, settled_next;
  Certificate<N> votes[4], high, learned_prepare, learned_precommit, learned_commit, decision_prepare;
  // `reports`: the timeouts of this view collected so far (spec 4.1, A1); at
  // quorum weight they are a timeout certificate. `learned_timeout`: the
  // highest timeout certificate seen, not yet journaled; `parsed_timeout` the
  // one a timeout message carried.
  NewViews<N> reports, learned_timeout, parsed_timeout;
  // Layout only: what this change made of these members (one certificate
  // fewer, two NewViews more) is 8 bytes short of a multiple of 16; this
  // keeps every member after them where it was modulo 16 (see Arrival::layout:
  // a 16-byte vector copy from an address aligned to 8 faults, CUDA error 716).
  // tests/ptx_vector_alignment.py found four such moves in resume_output.
  uint64_t timeout_layout;
  Vote parsed_vote;
  NewView<N> parsed_report;
  // The pool: POOL_WINDOWS windows of requests (fix C). A window, the stream
  // since the view's base node, stays H events.
  static constexpr uint32_t POOL = POOL_WINDOWS * H;
  auth::Request requests[POOL], request, tentative_events[H];
  auth::State<R,S,H> tentative, stream_candidate;
  // The state roots of those two states, when they are already known from the
  // computation that produced them (a certified node, or a window's output
  // hashed where it was materialized). Hashing a whole market again just to
  // name a state this actor already named is avoided; when a root is not
  // known it is computed. A root is only ever copied from a hash of that exact
  // state, and every path that changes a state sets or clears its flag.
  uint8_t tentative_root[32], stream_root[32];
  uint32_t tentative_root_known, stream_root_known;
  // Set when the window that executed the last event also signed its receipt
  // (into `receipt`), so the leader does not sign it a second time.
  uint32_t receipt_signed, pad;
  auth::Result last_result;
  TentativeReceipt receipt;
  ReceiptScratch receipt_scratch;
  uint32_t request_count, request_scan, tentative_count, execution_ready, reports_ready;
  // The leader's pass over its pool. executed_mask marks the pooled requests
  // already executed in the tentative stream, so a pass visits only the others.
  // A pass that reaches the end having executed nothing means the ready window
  // is complete (window_ready); one that executed something goes round again,
  // because a request waiting on an earlier nonce may now be able to run.
  uint32_t pass_progress, window_ready;
#if TC_S5B
  static constexpr uint32_t MASK_WORDS = (POOL + 63) / 64;
  uint64_t executed_mask[MASK_WORDS];
#else
  uint64_t executed_mask;
#endif
  // The tentative stream across a change of view (carry_tail). tail_base is
  // the position of the node tentative_events start after, tail_history the
  // transcript root there. tail_kept: a stream from an earlier view is held
  // and has not yet been based in this one. tail_carried: the stream in use
  // was kept from an earlier view and this view's leader has not yet signed a
  // state that confirms it.
#if TC_FORMAT_B
  uint64_t tail_base;
  uint8_t tail_history[32]; // format B: the id of the node the stream is based on
  uint32_t tail_kept, tail_carried;
  // Format B: bumped every time the stream is based on a node (the kept trees'
  // version tag, auth.cuh set_version).
  uint64_t tentative_serial;
#else
  uint64_t tail_base;
  uint8_t tail_history[32];
  uint32_t tail_kept, tail_carried;
#endif
  uint64_t local_view, view_started, base_wait, executed_ahead, rejected_messages, accepted_messages, resource_deferrals;
  // The view this validator leads, as its proposal basis gives it (spec 4.2),
  // once it has based its stream there; and that view's term. term_base and
  // term_start: the base of the term this validator signs or follows
  // receipts in (receipt format 4) and its position.
  uint64_t lead_view, lead_term;
  uint8_t term_base[32];
  uint64_t term_start, term_pad;
#if TC_VS_TAIL_TERM
  uint64_t tail_term;  // the term of the stream's base (the term this validator last led or followed)
#endif
  uint64_t pruned_nodes, pruned_requests;
  // Arrival order as evidence (arrival.cuh). `arrivals` is this validator's log
  // of the requests it took in, with one entry beside each pooled request;
  // `arrival_signed` is the log root in the last receipt it signed. `audit`
  // is its check, as a follower, of the arrival numbers a leader signs.
  // Findings are counted and kept for whoever reads them; they change nothing
  // this actor accepts, executes or votes for.
  ArrivalLog<POOL> arrivals;
  uint8_t arrival_signed[32];
  ArrivalAudit<H> audit;
  uint32_t error, resume_cursor;
  uint32_t fetch_pending;
  uint8_t wanted[32];
  uint64_t source_rejections[N+1];
  // Falcon checkpoints (checkpoint.cuh): the signer worker, this validator's
  // newest own checkpoint, the newest held from each validator with the
  // cursor Pm they give, and the headers of its committed chain.
  CheckpointSigner signer;
  Checkpoint own, parsed_checkpoint;
  CheckpointBook<N> book;
  HeaderChain<B> chain;
  uint64_t checkpoints_received, checkpoints_refused;
  uint32_t own_valid, checkpoint_pad[3];
  // Falcon equivocation proofs held (a root's two checkpoints on incomparable
  // nodes), and the record a halt or a stop is staged from.
  Checkpoint conflicts[N][2];
  uint32_t conflict_valid[(N + 3) / 4 * 4];
  Command<N,H> halt_command;
#if TC_IDLE_HALT
  // TC_IDLE_HALT (off; record section 33): 1 while halt_command is known to be all zero (actor_halt zero-filled it
  // and put nothing in), so actor_halt need not zero-fill it again (two fills of a Command<N,H> every turn).
  // Every other writer of halt_command clears it.
  uint32_t halt_zero, halt_zero_pad[3];
#endif
  // Diagnostics for the end-to-end timing (globaltimer, nanoseconds), never
  // read by any rule: the views of this validator's own published proposals
  // and its durable decisions, newest last, 32 of each.
  uint64_t proposal_view[32], proposal_ns[32], decision_view[32], decision_ns[32];
  uint32_t proposals_logged, decisions_logged, timing_pad[2];
  // Fallback, stop and sunset (fallback.cuh).
  // ack: Pm since B1, the highest acknowledged certificate. restarts: the
  // restart reports of this regime received (signature checked; restart_point
  // checks the rest). fallback_command: the FALLBACK record staged, and
  // forwarded to the client once durable. sunset_order: a Falcon-quorum order
  // this validator puts in its next proposal as leader. fast_stop: a word
  // shared by this validator's markets: set when halt evidence is held in any
  // of them, it stops fast signing in all at once (F7); null, this market alone.
  Acknowledgement<N> ack;
  RestartSet<N> restarts;
  Command<N,H> fallback_command;
  SunsetOrder<N> sunset_order;
  // (restart.cuh/replica.cuh: HaltShare; null: this market alone.)
  HaltShare<N,H>* share;
  uint64_t share_pad;   // SunsetOrder<N> is 8 short of a multiple of 16
  uint64_t restarts_received, sunset_conflicts, history_peak, restart_wait_since;
  // Diagnostics: HELD records staged on their own (none since the slot), held
  // certificates carried by DECISION records, admissions refused for a full
  // tree, slot copies acknowledged.
  uint64_t held_alone, held_attached, history_full, held_slotted;
  uint64_t regime_first;   // the first view of the regime this validator fell back into (or, halted, last tried as its leader)
  // first_skips: first views a halted validator saw pass without a first
  // proposal (each a view wait): the next view's leader proposes instead.
  uint32_t sunset_pending, fallback_pending, restarts_tried, first_skips;
  // The leader of a regime's first view that could not propose for want of
  // F's history: the node it fetched; it tries again once that node is in its
  // tree, while it still leads that view (a measured delay of a
  // whole view wait, fixed 12 November). 48 bytes.
  uint32_t first_wanting, first_want_pad[3];
  uint8_t first_want[32];
  // Batched pool intake: requests
  // taken in this turn, in the order taken, waiting for their signature checks
  // on the grid; pooled at the start of the turn's drive (intake_flush). Last,
  // and a multiple of 16 bytes, so nothing before them moved.
  uint32_t intake_count, intake_pad[3];
  Intake intake[H];
  // The held certificate's durable slot (fallback.cuh, HeldSlot): last, so
  // nothing before it moved.
  HeldSlot<N,Bytes> slot;
  // The pinned state (spec 7 C1, "F's state: kept back to Pm", in its form of
  // 13 November): a copy of the tree entry of one node on the committed chain
  // at or below Pm. The tree is pruned at the committed node, as on the
  // integrated tree, so its occupancy no longer follows the checkpoint lag;
  // this one state is what the fallback starts from (pin_note, pin_restore).
  typename History<R,S,H,B>::Entry pin;
  uint32_t pin_valid, pin_pad[3];
  // This validator's own committed proposals (LEADER_PROPOSAL), node and
  // events only, the B newest: the ring of settled proposals keeps the ones it
  // stored from others (STORE_PREFIX, which it serves to peers); the pin needs
  // both to execute again from the pinned node to Pm. Never served.
#if TC_MAKER_SLOTS
  // With slots on each also keeps its slot section (the pin applies it first).
  struct Led { Node node; uint32_t count, pad[3]; auth::Request events[H];
               uint32_t section_len, section_pad[3]; uint8_t section[(slots::SECTION_MAX_BYTES + 15) / 16 * 16]; } led[B];
#elif TC_STREAM_RING
  struct Led { Node node; uint32_t count, pad[3]; EventSpan events; } led[B]; // in the stream ring
#else
  struct Led { Node node; uint32_t count, pad[3]; auth::Request events[H]; } led[B];
#endif
  uint32_t led_count, led_next, led_pad[2];
  uint64_t pin_moves, pin_reexecuted, pin_stale;   // diagnostics: copies, nodes re-executed, moves the ring could not bridge
  // The key of the last receipt head whose signature this follower found
  // valid (verify_tentative's `checked`; docs/receipts.md).
  // Device memory only; zero at start. Last, so nothing before it moved.
  uint8_t receipt_head_checked[32];
  // The node each of these slots' last
  // message names (proposal, prepare and pre-commit certificates, decision),
  // so that evidence about that exact node can end its retransmission to one
  // receiver; and the decided node's position. Last, a multiple of 16 bytes.
  uint8_t ended_node[4][32];
  uint64_t ended_position, ended_pad;
  // (c): the receipts of this view's events as signed, kept until their
  // window's last leaf is signed and the window goes out as one message
  // (emit_window); a receiver's leaf hashes while it checks a window.
  TentativeReceipt window_sent[H];
  uint8_t window_leaves[H][32];
#if TC_RECEIPT_PIECES
  // S5b: the piece fields of the window message being read (accept_window).
  WindowPiece window_piece;
#endif
#if TC_S5B
  // S5b: the largest window (or piece) message the leader queued, in bytes,
  // and the leaf count of the first window that did not fit one message.
  uint64_t window_bytes_max, window_bytes_failed;
#endif
#if TC_RECEIPT_PIECES
  // Pieces whose check failed (verify_piece): every leader in the runtime is
  // honest, so the runner requires 0.
  uint64_t pieces_refused, pieces_pad;
#endif
  // Window copies lost unsent (the light-load gap, 14 November; counted, they
  // change nothing): [0] windows whose client copy was unsent when a new
  // window took their slot (all H held), [1] follower copies unsent then,
  // [2] client copies unsent when a change of view or term erased the slot,
  // [3] follower copies unsent then (count_window_loss).
  uint64_t window_losses[4];
  // receipts_kept: set at a change of view when this leader kept window
  // messages it had not yet sent once (synchronize_view); settled at its next
  // stream base (execution_step). In what was padding.
  uint64_t windows_unsent, receipts_kept;
#if TC_S5C_LEAF_TERM_ONCE
  // S5c (item 3): the view's leader and term for the leaves of the window
  // accept_window is taking (leaf_leader_set 1 while it is).
  Term leaf_term; uint32_t leaf_leader, leaf_leader_set;
#endif
#if TC_S5C_LEAF_BASE_ONCE
  uint8_t leaf_base_node[32]; uint32_t leaf_base_at, leaf_base_extends, leaf_base_set, leaf_base_pad;
#endif
#if TC_S5C_WINDOW_ACK
  // S5c: per window slot, the piece it holds (its first leaf's position, its
  // term, the first 8 bytes of its window's tree): what a WINDOW_HELD names.
  uint64_t window_slot_first[H], window_slot_term[H], window_slot_tree[H];
  // A follower's latest pieces held (a ring, newest at ack_count - 1): the
  // WINDOW_HELD message names the newest ACK_ENTRIES of one signer. Its room
  // is one frame's worth of entries; an entry it no longer carries is said
  // again when that piece comes again (a lost acknowledgement costs one more
  // retransmission, nothing else).
  static constexpr uint32_t ACK_ENTRIES = 40;
  uint64_t ack_first[ACK_ENTRIES], ack_term[ACK_ENTRIES], ack_tree[ACK_ENTRIES];
  uint32_t ack_signer[ACK_ENTRIES], ack_pad;
  // acks_sent: WINDOW_HELD messages queued; acks_in: entries received (leader);
  // acks_matched: those that ended a copy.
  uint64_t ack_count, acks_sent, acks_in, acks_matched;
#endif
  // (c): a window message this follower could not take whole (a leaf waited
  // for the proposal, or for the grid), kept to be run again when its stream,
  // its vote or its view moves (held_mark). Taking a window again changes
  // nothing already taken: such leaves are compared, and audited once each.
  // Held windows, oldest first, packed in one store (13 November: with one
  // window kept, the newest, a demo run's follower kept replacing a window
  // that came before its proposal by the next, and audited nothing).
  // Capacity from the stream, not a chosen number: a follower holds a window
  // only while a leaf of it waits for the proposal of its own stream, whose
  // storage is H events, and each held window covers at least one of them
  // with no two the same (a copy of one held is not kept again); so H windows,
  // and their bytes are at most H windows of one leaf each, each at most
  // HELD_ONE bytes (header 56, head and signature 224, base proof up to
  // 4 x 93 = 372 with the 72 of its statement, counts 8, a leaf 196, a request
  // body up to 238: 1,094, rounded up to 1,152). Windows of an older stream
  // still held when a newer one arrives are let go at the next rerun; if the
  // store is full then, the newer window is not kept and held_dropped counts
  // it: what is lost is that window's arrival audit only (no vote, state or
  // proposal reads a held window; the follower takes events from proposals).
  static constexpr uint32_t HELD_WINDOWS = H, HELD_ONE = 1152, HELD_BYTES = HELD_WINDOWS * HELD_ONE;
  uint8_t held_store[HELD_BYTES];
  uint32_t held_offsets[HELD_WINDOWS], held_lengths[HELD_WINDOWS];
#if TC_S5C_HELD_RESUME
  // S5c: per held window, its leaves before this index were taken (or audited)
  // and wait on nothing: a rerun starts at it (accept_window `resume`).
  uint32_t held_next[HELD_WINDOWS];
#endif
#if defined(TC_LANE_HELD_VERIFIED) && TC_LANE_HELD_VERIFIED
#if !TC_S5C_HELD_RESUME
#error "TC_LANE_HELD_VERIFIED: with held resume"
#endif
  // Per held window, set only where it is stored (after its
  // verification passed in that call) and moved with its bytes: held_ok 1 and held_sum, the
  // held_sum_of its stored bytes. A rerun skips verification only while both hold.
  uint64_t held_sum[HELD_WINDOWS];
  uint32_t held_ok[HELD_WINDOWS];
#endif
#if defined(TC_LANE_HELD_EVENTS) && TC_LANE_HELD_EVENTS
#if !TC_S5C_HELD_RESUME || !TC_S5C_AUDIT_CURSOR || !TC_S5C_AUDIT_HISTORY
#error "TC_LANE_HELD_EVENTS: with held resume and the audit cursor"
#endif
  // Section 15: per held window whose last run took nothing (it waits at its first untaken leaf,
  // position held_pos): held_key, what that leaf's handling reads (held_wait_key) as it was then;
  // 0: run it at the next rerun. held_last_pos: accept_window's first untaken leaf, written as it goes.
  uint64_t held_key[HELD_WINDOWS], held_pos[HELD_WINDOWS];
  uint64_t held_last_pos, held_last_pad;
#endif
  uint64_t held_dropped, held_dropped_pad;
  // A window's leaf audited from the follower's own stored nodes
  // (audit_from_history): the events since the window's base, assembled.
  auth::Request audit_events[H];
  // history_audits: leaves audited that way. followed_ahead: times a follower
  // took its stream up at a proposal not yet committed (follow_proposal).
  uint64_t history_audits, followed_ahead;
  // Coverage (diagnostic, read by the runners' arrival check): for each
  // position, keyed by position modulo LEAF_SLOTS, position << 8 | what
  // became of this validator's receipt for it (LEAF_*). LEAF_SLOTS is the test
  // runs' position bound (the runtime runner's 4,096), not a protocol limit:
  // a longer run overwrites older entries, and the check reads only runs
  // within it.
  static constexpr uint32_t LEAF_SLOTS = 4096;
  uint64_t leaf_fate[LEAF_SLOTS];
#if TC_FORMAT_B && TC_MAKER_SLOTS
  // Format B with slots: the positions whose receipt the arrival audit held
  // (keyed by position modulo LEAF_SLOTS): once each by position. A run of
  // receipts ends at every placement point, so "once each in this run" alone
  // let a retransmitted or history-audited receipt of an earlier node be held
  // again (measured: 202 orders, checked 257 / 229 / 204 at the followers).
  uint64_t audited_once[LEAF_SLOTS];
#endif
#if TC_S5C_AUDIT
  // S5c (no slots): a compared receipt that arrived past a gap in the audit's
  // run, kept by position (modulo AUDIT_SLOTS) until the run reaches it
  // (audit_drain); and the positions audited, once each. Two windows' worth.
  static constexpr uint32_t AUDIT_SLOTS = 2 * H > LEAF_SLOTS ? 2 * H : LEAF_SLOTS;
#if TC_S5C_AUDIT_HISTORY
  // S5c: also the window's base node and the leaf's request, so a kept receipt
  // whose events the stream no longer holds is audited from stored nodes.
  struct alignas(16) PendingAudit { Arrival seen; uint8_t base[32], base_node[32], request[32]; uint64_t position, term; uint32_t signer, pad; uint64_t pad2; };
#else
  struct alignas(16) PendingAudit { Arrival seen; uint8_t base[32]; uint64_t position, term; uint32_t signer, pad; uint64_t pad2[3]; };
#endif
  static_assert(sizeof(PendingAudit) % 16 == 0, "16-byte copies (see Arrival::layout)");
  PendingAudit audit_pending[AUDIT_SLOTS];
  uint64_t audited_once[AUDIT_SLOTS];
  uint64_t audits_kept, audits_drained, positions_led, positions_led_pad;
#if TC_S5C_AUDIT_HISTORY
  // audit_drain's own receipt and base proof (only statement.node is read), and
  // its guard against re-entry from audit_from_history.
  TentativeReceipt drain_receipt;
  Certificate<N> drain_proof;
  uint32_t draining, drain_pad;
  uint64_t drained_from_history, drain_pad2;
#endif
#if TC_S5C_AUDIT_CURSOR
  // S5c: the in-order audit cursor (audit_cursor_place): the next position to
  // audit in (cursor_signer, cursor_term, cursor_base); 0 before the first.
  // PendingAudit::pad is 1 for a receipt named gone (passed, not audited).
  uint64_t cursor_next, cursor_term;
  uint8_t cursor_base[32];
  uint32_t cursor_signer, cursor_pad;
  uint64_t audits_gone, cursor_starts;
  // cursor_skips: positions the cursor passed without their receipt because
  // they were committed (a receipt that comes later is audited on its own,
  // as before the cursor). led_high: the highest position this validator led
  // (positions_led counts each once: a stream executed again is not led again).
  uint64_t cursor_skips, led_high;
#endif
#endif
  uint32_t held_count, held_source, window_waited, held_pad;
  uint64_t held_mark, held_runs;
  // Pool admission and the pass (docs/keys-and-identity.md),
  // diagnostic counts: requests refused at admission; pooled requests the
  // leader's pass reached and could not run (none should be: the pass is
  // first in, first out), with the last such answer; and root requests that
  // waited for an earlier root nonce (case a', an open question: root
  // nonces stay consecutive). 16 bytes, at the end.
  uint32_t admission_refusals, pass_skips, pass_skip_reason, root_waits;
  // Catch-up from a peer's journal (catchup.cuh):
  // this validator's own journal kept in device memory to serve (attached by
  // the host's provisioning; none: it serves nothing), and the executor of its
  // own catch-up. Last, and multiples of 16 bytes, so nothing before them moved.
  JournalStore store;
  CatchUp<N,H,B> catchup;
  // Halt evidence latched at intake (spec 2.11: a checkpoint on a node off the
  // holder's chain "is kept as possible halt evidence"): the first verified
  // checkpoint of each validator that names a node neither an ancestor nor a
  // descendant of this validator's committed node when it arrives. The book
  // keeps only each validator's newest checkpoint, so its next ordinary one
  // replaced the evidence before this validator's turn could act on it
  // (measured, runtime, 13 November). Never overwritten; a node incomparable
  // with the committed node stays so as the committed node moves forward.
  Checkpoint halt_evidence[N];
  uint32_t halt_latched[(N + 3) / 4 * 4];
  // Diagnostic (no rule reads it): the first stage that ran out of memory or
  // storage (ACTOR_MEMORY): the command's kind, the result, where it came
  // from, and the history tree then: entries held, entries past the committed
  // node on its branch, entries on no branch through the committed node.
  uint32_t memory_kind, memory_result, memory_origin, memory_history, memory_ahead, memory_off, memory_pad[2];
  // The certificate this validator's consensus journal last carried (in a
  // DECISION record, actor_attach_held): its covered node's view, and the
  // regime. Peers catching up from this journal check Falcon-covered history
  // against those certificates (catchup_certificate), so a DECISION carries
  // the book's cover whenever it is newer than this, whether or not the slot
  // has already made it durable. Device memory only: zero at start and after a
  // restart (the next DECISION then carries the cover once more). Last, 16 bytes.
  uint64_t carried_view, carried_regime;
  // Self-contained Falcon equivocation proofs (checkpoint_statement.cuh,
  // ConflictProof; 14 November): proofs[i] is the one held for conflicts[i]
  // when proof_valid[i] (made here, conflict_make, or received and checked,
  // accept_conflict); the STOP record and its forwarding carry it.
  // parsed_conflict: a received one being checked. proof_mark: what the
  // sources looked like at the last attempt to make one (conflict_produce),
  // so the walk runs again only when they moved. Counts are diagnostics.
  // Last, multiples of 16 bytes, so nothing before them moved.
  ConflictProof proofs[N], parsed_conflict;
  uint32_t proof_valid[(N + 3) / 4 * 4];
  uint64_t proof_mark, conflicts_received, conflicts_refused, conflicts_made, conflicts_unwalked, conflicts_forwarded;
#if TC_MAKER_SLOTS
  // Maker slots (spec 2 section 4.4). The slot section of the node this
  // leader's stream builds: read from the mailboxes when the stream is based
  // (slot_stream_start), applied to `tentative` before its first request,
  // proposed with the node (its bytes in the command, its hash in node.slots).
  // A follower never executes a tentative request with slots on: it takes the
  // stream up at the proposal (take_receipt), which carries the section.
  SlotProposer proposer;
  SlotMailbox mailbox_copy;
  uint64_t mailbox_pad;
  uint32_t stream_section_len, stream_section_pad[3];
  uint8_t stream_section[(slots::SECTION_MAX_BYTES + 15) / 16 * 16];
  uint8_t stream_section_hash[32];
  uint64_t sections_started, sections_nonempty;
  // Carried tails with slots on (slot_stream_cut): after its proposal the
  // leader applies the next node's section at the proposed node's end before
  // it executes past it, so the tail can be carried into the next view. The
  // cut's view, position, the market digest there (the proposed node's final
  // state's; the digest chains every event and placement point), whether the
  // last base_stream carried a cut tail, and how many cuts were made.
  uint64_t cut_view, cut_position, cut_carried, sections_cut;
  // Whether stream_section went into a proposal; a section that did not is
  // forgotten by the proposer when its stream is dropped (slot_proposer_forget).
  // catchup_sections_nonempty: catch-up nodes staged whose section has an entry.
  uint64_t section_proposed, catchup_sections_nonempty;
  uint8_t cut_digest[32];
#endif
#if TC_NODE_TIME
  // Agreed time (node_time.cuh): this validator's host clock ring (null: no clock),
  // what the card last saw of it, and how many cuts were stamped without a fresh clock.
  const ClockRing* clock;
  ClockView clock_view;
  uint64_t clock_fresh_ns, clock_stale_cuts;
  // The voter's side (section 1.1 rules 2 to 4; section 3.2), made in accept_message
  // before a live proposal of the current view is staged. stamp_stale: the stream's
  // stamp was taken without a fresh clock (this leader does not propose on it).
  // time_first_*: the newest live proposal judged (its id) and this validator's clock
  // when it first arrived (kept over its holds and retransmissions). The proposal held
  // as EARLY (as it came; time_hold_t its time), retried from drive once the clock
  // passes. Counts: held, retried, refused late / below the parent, no vote (no
  // fresh clock), refused by the carry rule, live proposals staged (voted on), this
  // leader's proposals staged; the most a judged node's time was ahead of this
  // validator's clock (t - now) and behind it at first arrival (arrival - t).
  uint64_t stamp_stale, time_first_ms, time_hold_t, time_held, time_retried, time_late, time_below, time_no_vote;
  uint64_t carry_refused, live_staged, lead_proposals, time_max_ahead, time_max_behind, nt_withheld;
  uint32_t time_hold_len, time_hold_source, time_hold_pad[2];
  TimeParams time_p;  // the genesis time parameters (the runtime sets them; default time_params())
  uint64_t time_p_pad;
  uint8_t time_first_id[32];
  uint8_t time_hold[(Bytes + 15) / 16 * 16];
  // The stamp's age (record section 8 item 1): an empty stream re-stamped (time_restamps),
  // a node with events proposed because its stamp aged (time_age_cuts); arrival - t at
  // first arrival in 100 ms buckets (the last: 1,500 ms and more); events (and applied
  // imports) a re-stamp let go (time_restamp_dropped: 0 unless broken, the runner checks).
  uint64_t time_restamps, time_age_cuts, time_restamp_dropped, time_behind_hist[16];
  // Arrival at receipt (record section 8 item 1b): nt_rx_first_ms, the receipt time of the
  // first fragment of the message being accepted (the network callers set it around
  // accept_message from the link's ready_first_ms; 0 otherwise: a held message's retry).
  // Ages in 100 ms buckets (the last: 1,500 ms and more) and their maxima: the leader's
  // stamp age when it stages its own proposal; a voter's transit (receipt - t) and wait
  // (first judgement - receipt) for each live proposal it judges first.
  // time_restamp_full_due: turns at which a leader's unproposed stream WITH events had a
  // stamp transit/2 old (the re-stamp's moment, which the emptiness guard refuses; what
  // broken build 12 needs reached; record section 4.2).
  uint64_t nt_rx_first_ms, lead_age_max, transit_max, wait_max, time_restamp_full_due;
  uint64_t lead_age_hist[16], transit_hist[16], wait_hist[16];
  // A kept tail at this leader's view start whose stamp is already past tolerance + transit
  // (record section 8 item 1c; merged-tree record section 10): time_carry_stale, such tails
  // met where carry_tail would carry them (dropped: re-executed under a fresh stamp);
  // time_carry_stale_kept, stale tails actually carried (0 unless broken).
  uint64_t time_carry_stale, time_carry_stale_kept;
#endif
#if TC_VIEW_SYNC
  // Timeouts this validator staged because more than a
  // third of the weight had timed out its view (view_join); a count, read by the runtime.
  uint64_t view_joins, view_joins_pad;
#endif
#if TC_NODISK
  // Fresh fast keys (docs/keys-and-identity.md). key_pending[v]: a KEY grant validator
  // v sent, checked, for the next node this validator leads (one a validator; a newer epoch replaces it).
  // rejoining: this validator's key is not the committee's yet (its machine was lost): it signs nothing until
  // its key is in force, and sends own_grant once caught up. Counts: grants carried in nodes, KEY messages
  // taken, refused, signing commands not staged for want of a key in force.
  KeyGrant key_pending[N], own_grant;
  uint32_t key_pending_valid[(N + 3) / 4 * 4];
  uint32_t rejoining, own_grant_sent, key_pad[2];
  uint64_t keys_carried, key_msgs_taken, key_msgs_refused, key_abstained;
#endif
#if TC_HOLD_NEXT_PROPOSAL
  // A live proposal for the view this validator is
  // about to enter (its view + 1), signed by its sender, kept as it came (one; a newer one of that view
  // replaces it) and taken again, through accept_message and every check there, once this validator is
  // in that view (drive); let go of when the view entered is a later one. Counts: held, taken again,
  // let go of.
  uint8_t next_hold[(Bytes + 15) / 16 * 16];
  uint32_t next_hold_len, next_hold_source;
  uint64_t next_hold_view, next_held, next_retried, next_dropped, next_hold_pad;
#endif
#if TC_BODY_ASKS_HEADER
  // peer_transport.cuh want_header: per peer, the header hash its refused body part named (want_next, a
  // pending ask in want_pending's bit), and the last one asked for and when (want_hash, want_at).
  uint8_t want_next[N][32], want_hash[N][32];
  uint64_t want_at[(N + 1) / 2 * 2];
  uint32_t want_pending, want_pad[3];
#endif
#if TC_NT_FRESH_LEAD
  // Turns a leader's stream, stamped without a fresh clock,
  // ran nothing (fresh_lead_held), and such empty streams stamped again once the clock
  // was fresh (fresh_lead_restamps).
  uint64_t fresh_lead_held, fresh_lead_restamps;
#endif
#if TC_SETTLEMENT
  // Imports on the runtime (docs/oracle.md).
  // import_ended: the stream's last event is an import, which ends its node: the
  // leader executes nothing more until the next node (base_stream). Counts:
  // imports this leader pooled from its ring and applied; proposals held because
  // this validator's ring did not hold their import row yet, and retried.
  uint32_t import_ended, imports_pooled, imports_applied, imports_held;
  // catchup_import_waits: turns a catch-up node waited for its import row (catchup_drive).
  uint32_t imports_retried, import_hold_source, import_hold_len, catchup_import_waits;
  // The held proposal (the message as it came) and its import row's ring key.
  settle::RingRow import_hold_row, import_build_row;
  uint8_t import_build_id[32];
  uint8_t import_hold[Bytes];
#endif
#if TC_PROPOSAL_FRAGMENTS
  // S5b B (command_fragments.cuh): the node each peer is sending (proposals
  // and fetch answers), and the one each peer's journal is serving (catch-up).
  // Counts: completed, refused, fragment messages queued.
  CommandAssembly<N,H> assembly[N], catchup_asm[N];
  uint64_t frag_complete, frag_refused, frag_queued, frag_pad;
#endif
#if TC_S5B_POOL_EPOCH
  // Counts the pool's compactions (positions moved): a window checked whole
  // at its first output stays valid while this is unchanged (tentative_job.cuh bound).
  uint64_t pool_epoch, pool_epoch_pad;
#endif
#if TC_S5C_FRAG_ID_CACHE && TC_PROPOSAL_FRAGMENTS
  // S5c: transport ids of fragment messages, by (header hash, index), of the
  // last FID_NODES nodes this validator sent or received in fragments: a node
  // sent again (a fetch answer) queues its fragments without hashing each.
  static constexpr uint32_t FID_NODES = 4;
  uint8_t fid_hash[FID_NODES][32];
  uint8_t fid_ids[FID_NODES][FRAG_SLOTS][32];
  uint32_t fid_has[FID_NODES][FRAG_SLOTS];
  uint32_t fid_next, fid_pad[3];
  uint64_t fid_hits, fid_misses;
#endif
#if TC_S5C_REQUEST_SEEN
  // S5c: transport ids of REQUEST messages whose request is in the pool (or
  // spent): a later identical message is dropped before it is decoded,
  // taken in or checked (it would be answered "already held" after all of
  // that). Cleared when the pool lets go of a request that was not spent (a
  // trade whose session it no longer knows), and when half full.
  static constexpr uint32_t SEEN = 4 * H;
  uint8_t seen_ids[SEEN][32];
  uint32_t seen_count, seen_pad[3];
  uint64_t seen_drops, seen_clears;
#endif
#if TC_STREAM_RING
  // The stream ring (event_ring.cuh): every event this validator stores, once,
  // TC_STREAM_RING_FACTOR x H slots. ring_holds: turns a leader held its
  // proposal for want of room (refusals are the ring's own count). Last, so
  // nothing before it moved.
#ifdef TC_STREAM_RING_EVENTS
  static constexpr uint64_t RING_EVENTS = TC_STREAM_RING_EVENTS; // test builds: an absolute size (the full ring's tests)
#else
  static constexpr uint64_t RING_EVENTS = uint64_t(TC_STREAM_RING_FACTOR) * H;
#endif
  static_assert(RING_EVENTS % 2 == 0, "ring storage by 16 bytes (888 x even)");
  EventRing ring;
  uint64_t ring_holds, ring_pad;
  auth::Request ring_slots[RING_EVENTS];
#if TC_S5C_LEAF_RING
  uint8_t ring_leaf_bytes[RING_EVENTS][32];
  uint64_t ring_leaf_tags[RING_EVENTS];
#endif
#endif
#if TC_CORE_B
  auth::AuthorityPrefixCheckpoint<R> exec_authority_prefix;
#endif
};
#if TC_S5B
// S5b: the pool's executed mask, one bit per pooled request, POOL bits in words.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN bool pool_executed(const Actor<R,S,H,B,N,Bytes>& a, uint32_t i) {
#ifdef TC_BREAK_S5B_MASK_WORD
  // Broken build: only the first word is read (the one-word mask's reach).
  return i < 64 && ((a.executed_mask[0] >> i) & 1);
#else
  return i < Actor<R,S,H,B,N,Bytes>::POOL && ((a.executed_mask[i / 64] >> (i % 64)) & 1);
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void pool_mark(Actor<R,S,H,B,N,Bytes>& a, uint32_t i) {
  if (i < Actor<R,S,H,B,N,Bytes>::POOL) a.executed_mask[i / 64] |= uint64_t(1) << (i % 64);
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void pool_unmark(Actor<R,S,H,B,N,Bytes>& a, uint32_t i) {
  if (i < Actor<R,S,H,B,N,Bytes>::POOL) a.executed_mask[i / 64] &= ~(uint64_t(1) << (i % 64));
}
// The prune's compaction (prune_pool): position `from` moves down to `to`
// (to < from), and the positions a compaction left behind are cleared.
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void pool_move(Actor<R,S,H,B,N,Bytes>& a, uint32_t from, uint32_t to) {
  if (pool_executed(a, from)) pool_mark(a, to); else pool_unmark(a, to);
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void pool_trim(Actor<R,S,H,B,N,Bytes>& a, uint32_t live, uint32_t count) {
#ifdef TC_BREAK_S5B_TRIM
  // Broken build: the positions a compaction left behind keep their marks.
  (void)a; (void)live; (void)count;
#else
  for (uint32_t i = live; i < count; ++i) pool_unmark(a, i);
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,uint32_t B,uint32_t N,uint32_t Bytes>
TC_FN void pool_clear(Actor<R,S,H,B,N,Bytes>& a) {
  for (uint32_t w = 0; w < Actor<R,S,H,B,N,Bytes>::MASK_WORDS; ++w) a.executed_mask[w] = 0;
}
#endif
