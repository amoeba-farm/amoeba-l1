#pragma once
// The keyless sink's half of the bridge board (core_b_bridge_board.cuh; docs/bridge.md).
// Included at the end of core_b_live_sink.cu. One thread, launched by the driver on the sink's own execution
// stream between turns (so it reads the committed state while no turn is changing it): every POSTED job is
// checked against this validator's chain and its exact message written, or refused.
//
// OBSERVE: `data` is the Ledger account (amoeba_bridge state.rs: kind 3, bump, mint, recipient, deposited,
//   released; 82 bytes) this validator's host read from its own Solana RPC endpoint. Checked: a ledger of the
//   configured mint, its recipient this account's (sha256("amoeba/bridge/recipient/v2" || chain id || the
//   account's Falcon root public key; the account keyed: a genesis root or a slot an OPEN gave its key, this term
//   included), deposited above the committed received. Message: the deposit
//   observation (bridge_chain.cuh deposit_message) for that total; purpose HOT_DEPOSIT.
//   An OPENING deposit's job (security review finding 5; docs/bridge.md): the ledger, then the hash of the key the
//   keyless slot is to open with (82 + 32 bytes). Checked: the slot keyless, both KEY parts of that key pending for
//   it in the committed state, the slot bound to no other key (auth.cuh open_funded), and the ledger's recipient that
//   key's (the same derivation). Message: bridge_chain.cuh deposit_key_message (112 bytes, the key hash last).
// RELEASE: `data` is a withdraw request, `position` where it committed, `destination` the token account.
//   Checked: the request is a CASH withdraw of this account (its bytes' id is the committed receipt's at that
//   position, applied, for its amount: the chain verified its root signature there), whose destination
//   commitment is the destination's; the account's outbound total after it is the one the withdraw scan queued
//   it with (below), else the committed sent less every later applied withdraw of the account (all still in the
//   receipt ring, else TOO_OLD). Message: the release
//   ("amoeba/bridge/release/v1" || program || mint || recipient || outbound after || amount || destination ||
//   set version, 176 bytes: the program's own layout); purpose BRIDGE_RELEASE.
//   With the request's signed WITHDRAW FACT after it in `data` (below), the outbound total after comes from the
//   fact (the ordering module checks the fact's signature with its own bridge key), so a withdraw is released
//   whenever it is asked for: after its receipt left the ring, or in a later term. Without one, from the queue or
//   the ring.
// WITHDRAW FACT (the sink's own, every turn): every applied withdraw committed since the last turn is queued with
//   its outbound total after it (core_b_bridge_facts.cuh scan: the pass reads every receipt it needs, so the total
//   never depends on a later receipt, and it never waits for a slot); from the queue, in order,
//   "amoeba/bridge/withdraw-fact/v1" (zero-padded to 32) || chain id || market (u32) || account (u32) ||
//   request id (32) || amount (u64) || outbound total after (u64) || position (u64) (128 bytes), written into one
//   of the board's last FACT_SLOTS slots for the ordering module to sign with the bridge key; the host keeps the
//   signed facts across terms (the validator's own record, which only its bridge key could have signed).
#include "core_b_bridge_board.cuh"
#include "core_b_bridge_facts.cuh"

namespace tc::bridge_sink {
namespace bb = tc::bridge_board;
namespace bc = tc::bridge_chain;
__device__ bb::Board* board;
__device__ uint8_t config[bb::CONFIG_BYTES];   // chain id, program, mint
__device__ uint32_t configured;
__device__ uint64_t scanned;          // the last committed position whose withdraw (if any) is queued
#if TC_MARKET_TRANSFER
__device__ uint64_t transfer_scanned; // the last committed position whose TRANSFER_OUT (if any) has its fact (write_transfer_facts)
#endif
__device__ unsigned long long fact_counts[3];   // facts written, positions no longer in the ring (gaps), scans
namespace bf = tc::bridge_facts;
__device__ bf::Queue fact_queue;                   // withdraws scanned, their facts not written yet (core_b_bridge_facts.cuh)
__device__ uint32_t tally_stamp[runtime::ROOTS], tally_pass;   // the scan's per-account running totals
__device__ uint64_t tally_run[runtime::ROOTS];
__device__ bf::Counts scan_counts;
#define TC_BRIDGE_FACT_DOMAIN "amoeba/bridge/withdraw-fact/v1"
__device__ bb::Verdicts verdicts;              // what the ordering module may sign (device memory, never mapped)
__device__ bb::Job work;                       // a posted job's inputs, copied off the mapped board before any check

// The job's inputs, copied once: every check and the message read this copy, so the host cannot change a byte
// between a check and the message.
__device__ inline bool take(const bb::Job& posted) {
  work = {};
  work.kind = posted.kind; work.account = posted.account; work.length = posted.length;
  work.position = posted.position; work.set_version = posted.set_version;
  if (work.length > bb::DATA_BYTES) return false;
  // The whole data area: a release's signed fact lies after the request (release reads it from this copy).
  for (uint32_t i = 0; i < bb::DATA_BYTES; ++i) work.data[i] = posted.data[i];
  for (uint32_t i = 0; i < 32; ++i) work.destination[i] = posted.destination[i];
  return true;
}
// The verdict for slot `s` (the checked message), then the host's copy on the board.
__device__ inline void give(uint32_t s, bb::Job& j) {
  auto& v = verdicts.slots[s];
  volatile uint32_t* sequence = &v.sequence;
  *sequence = *sequence + 1;                    // odd: being written
  __threadfence();
  v.armed = 0; v.purpose = work.purpose; v.message_length = work.message_length;
  for (uint32_t i = 0; i < bb::MESSAGE_BYTES; ++i) v.message[i] = i < work.message_length ? work.message[i] : 0;
  // A release checked against its fact (release: the fact's domain right after the request) takes the fact along.
  const uint8_t fact_domain[32] = TC_BRIDGE_FACT_DOMAIN;
  const bool withdrawal = work.purpose == bb::BRIDGE_RELEASE && work.length + bb::FACT_BYTES + 64 <= bb::DATA_BYTES &&
               bc::same(work.data + work.length, fact_domain, 32);
#if TC_MARKET_TRANSFER
  v.fact_length=withdrawal ? bb::FACT_BYTES+64 : work.purpose==bb::HOT_TRANSFER_IN ? bb::MAX_SIGNED_FACT_BYTES : 0;
  const uint8_t* data=withdrawal ? work.data+work.length : work.data;
  for (unsigned i=0;i<bb::MAX_SIGNED_FACT_BYTES;++i) v.signed_fact[i]=i<v.fact_length?data[i]:0;
#else
  v.has_fact=withdrawal;
  for (uint32_t i = 0; i < bb::FACT_BYTES + 64; ++i) v.fact[i] = v.has_fact ? work.data[work.length + i] : 0;
#endif
  __threadfence();
  *reinterpret_cast<volatile uint32_t*>(&v.armed) = 1;
  *sequence = *sequence + 1;                    // even: done
  __threadfence();
  for (uint32_t i = 0; i < bb::MESSAGE_BYTES; ++i) j.message[i] = v.message[i];
  j.message_length = work.message_length; j.purpose = work.purpose; j.total = work.total; j.amount = work.amount;
}
__device__ inline void withdraw_verdict(uint32_t s) {
  *reinterpret_cast<volatile uint32_t*>(&verdicts.slots[s].armed) = 0;
  __threadfence();
}

__device__ inline void recipient_of(const uint8_t* root_public, uint8_t out[32]) {
  const uint8_t domain[] = TC_BRIDGE_RECIPIENT_DOMAIN;
  Sha256 h; sha_init(&h); sha_update(&h, domain, sizeof(domain) - 1); sha_update(&h, config, 32);
  sha_update(&h, root_public, crypto::falcon::PUBLIC_BYTES); sha_final(&h, out);
}

__device__ inline bool is_applied_withdraw(const auth::Receipt& r) {
  // Falcon-only roots store applied CASH withdraws with root 1; paired roots apply them at SLH_PART 11 with root 2
  // (a backup_open receipt has CONTROL_STATUS != STATUS_ACCEPTED and notional 0, so it never matches). The op is the
  // receipt's session word (auth.cuh root_receipt_word): oracle cash (OP_ORACLE_IN) has a withdraw's outcome but
  // does not raise `sent` (security review finding 3).
  return (r.root == 1u || r.root == 2u) && r.result.kind == auth::CASH && r.session == OP_WITHDRAW &&
         r.result.trade.status == STATUS_ACCEPTED && r.result.trade.notional != 0;
}
__device__ inline bool withdraw_receipt_id(const auth::Receipt& r, uint8_t out[32]) {
#if TC_MARKET_TRANSFER
  if (r.root==1u) { __builtin_memcpy(out,r.request,32); return true; }
  const auto* meta=auth::cash_record(r);
  if (!meta) return false;
  __builtin_memcpy(out,meta->cash_id,32); return true;
#else
  if (r.root == 1u) {
    for (uint32_t i = 0; i < 32; ++i) out[i] = r.request[i];
    return true;
  }
  if (r.root == 2u) return auth::backup_cash_root(r.result.position, r.request, out);
  return false;
#endif
}

// An opening deposit's recipient: the key named by `named` whose two KEY parts are pending for keyless slot `a` in
// `st` (a complete entry's parts hash to its name: auth.cuh pending_bucket_part), the slot bound to no other key.
template<typename St>
__device__ bool opening_recipient(const St& st, uint32_t a, const uint8_t named[32], uint8_t who[32]) {
  if (tc::auth::root_keyed(st, a)) return false;
  const uint64_t bound = st.roots[a].revoked;
  if (bound && bound != tc::auth::funding_tag(named)) return false;
  const uint32_t e = tc::auth::pending_entry(st, a, named);
  if (e >= tc::auth::PENDING_KEYS || st.pending[e].have != 3) return false;
  recipient_of(&st.pending[e].part[0][0], who);
  return true;
}

template<typename St, typename G>
__device__ uint32_t observe(bb::Job& j, const St& st, const G& genesis) {
  constexpr uint32_t LEDGER = 82;
  if ((j.length != LEDGER && j.length != LEDGER + 32) || j.data[0] != 3) return bb::NOT_A_LEDGER;
  if (!bc::same(j.data + 2, config + 64, 32)) return bb::WRONG_MINT;
  // A keyless slot has no recipient but in an opening deposit's job, which names the key (opening_recipient). The
  // account's immutable bridge recipient: carried from an earlier term's ROOT_CHANGE, else derived from its genesis
  // key (keyed at term start) or opened_keys[a].key (opened this term), so a ROOT_CHANGE never moves an account's
  // Solana deposit address.
  const bool opening = j.length == LEDGER + 32;
  const uint8_t* named = j.data + LEDGER;
  uint8_t zero = 0;
  for (uint32_t i = 0; opening && i < 32; ++i) zero |= named[i];
  if (opening && !zero) return bb::WRONG_RECIPIENT;
  uint8_t who[32];
  if (opening ? !opening_recipient(st, j.account, named, who)
              : !::bridge_recipient_of(st, genesis, config, j.account, who)) return bb::WRONG_RECIPIENT;
  if (!bc::same(j.data + 34, who, 32)) return bb::WRONG_RECIPIENT;
  const uint64_t deposited = bc::rd64(j.data + 66);
  if (deposited <= st.market.accounts[j.account].received) return bb::NOTHING_NEW;
  if (opening) bc::deposit_key_message(j.message, auth::signing_chain(genesis.id), MARKET, j.account, deposited, named);
  else bc::deposit_message(j.message, auth::signing_chain(genesis.id), MARKET, j.account, deposited);
  j.message_length = opening ? bc::KEY_MESSAGE_BYTES : bc::MESSAGE_BYTES;
  j.total = deposited; j.amount = 0; j.purpose = bb::HOT_DEPOSIT;
  return bb::OK;
}

#if TC_MARKET_TRANSFER
__device__ bb::Registry registry;
__device__ crypto::ed25519::VerifyScratch proof_scratch;
template<typename St,typename G>
__device__ uint32_t observe_transfer(bb::Job& j,const St& st,const G& genesis) {
  const auto* f=j.data; const uint8_t domain[32]="amoeba/xfer/fact/v1";
  constexpr uint32_t F=xfer::FACT_BYTES;
  if (j.length!=F+64 || j.position || j.set_version || auth::any_byte(j.destination,32) ||
      !bc::same(f,domain,32) || !bc::rd64(f+112) || !bc::rd64(f+120)) return bb::BAD_FACT;
  if (bc::rd32(f+108)!=j.account || bc::rd32(f+100)!=MARKET ||
      !bc::same(f+64,auth::signing_chain(genesis.id),32)) return bb::WRONG_DESTINATION;
  auto* x=xfer::section(st.market); unsigned src=xfer::peer(x,bc::rd32(f+96));
  if (src==xfer::count || src==xfer::self) return bb::BAD_FACT;
  auto* l=xfer::lane(x,src);
  if (!bc::same(f+32,l+8,32) || bc::rd32(f+104)>=bc::rd32(l+4) || local.role>=4 ||
      !crypto::ed25519::verify_valid_key(xfer::roster[local.role],32,f,F,f+F,64,proof_scratch)) return bb::BAD_FACT;
  const uint64_t seq=bc::rd64(f+112), amount=bc::rd64(f+120), cursor=bc::rd64(l+48);
  if (seq<=cursor) return bb::NOTHING_NEW;
  if (seq-1!=cursor) return bb::SEQUENCE_GAP;
  if (amount>CO_TOTAL_MAX || xfer::wide(f+128)!=xfer::wide(l+72)+amount) return bb::BAD_FACT;
  if (bc::rd64(f+176) && (bc::rd64(f+176)&7)!=1) return bb::BAD_FACT;   // the open tag: 0 or a funding tag
  uint8_t hash[32]; Sha256 h; sha_init(&h); sha_update(&h,f,F); sha_final(&h,hash);
  bc::observation(j.message,f+64,f+32,genesis.id,MARKET,bc::rd32(f+96),j.account,seq,amount,hash,bc::rd64(f+176));
  j.message_length=200; j.purpose=bb::HOT_TRANSFER_IN; j.amount=amount; j.total=seq;
  return bb::OK;
}
#endif
template<typename St, typename G>
__device__ uint32_t release(bb::Job& j, const St& st, const G& genesis, auth::Parsed& p) {
  if (st.market.test_faucet) return bb::FAUCET_BUILD;  // a faucet deposit's receipt reads as a withdraw's
  if (!auth::parse(j.data, j.length, p) || p.kind != auth::CASH || p.trade.op != OP_WITHDRAW ||
      p.account != j.account || p.market != MARKET) return bb::NOT_A_WITHDRAW;
  const uint64_t amount = p.trade.reserved[0];
  // The commitment (reserved[1..2], little-endian words: the hash's first 16 bytes in order).
  uint8_t commitment[32];
  {
    const uint8_t domain[] = "amoeba/withdraw-destination/v1";
    Sha256 h; sha_init(&h); sha_update(&h, domain, sizeof(domain) - 1); sha_update(&h, j.destination, 32);
    sha_final(&h, commitment);
  }
  uint8_t zero = 0;
  for (uint32_t i = 0; i < 16; ++i) zero |= j.data[auth::HEADER_BYTES + 48 + i];
  if (!zero || !bc::same(j.data + auth::HEADER_BYTES + 48, commitment, 16)) return bb::WRONG_DESTINATION;
  uint8_t id[32];
  {
    const uint8_t domain[32] = "amoeba/tensor/request/v1";
    Sha256 h; sha_init(&h); sha_update(&h, domain, 32); sha_update(&h, j.data, p.signed_len); sha_final(&h, id);
  }
  if (!amount) return bb::NOT_A_WITHDRAW;
  uint64_t after = 0;
  const uint8_t* fact = j.data + j.length;
  const uint8_t fact_domain[32] = TC_BRIDGE_FACT_DOMAIN;
  if (j.length + bb::FACT_BYTES + 64 <= bb::DATA_BYTES && bc::same(fact, fact_domain, 32)) {
    // The validator's own fact (its signature is checked by the ordering module before it signs the release).
    if (!bc::same(fact + 32, auth::signing_chain(genesis.id), 32) || bc::rd32(fact + 64) != MARKET ||
        bc::rd32(fact + 68) != j.account || !bc::same(fact + 72, id, 32) || bc::rd64(fact + 104) != amount ||
        bc::rd64(fact + 112) < amount || bc::rd64(fact + 120) != j.position) return bb::BAD_FACT;
    after = bc::rd64(fact + 112);
  } else if (const auto* e = bf::find(fact_queue, j.position)) {
    // Queued by the withdraw scan: its total after it, as its fact will say.
    if (e->account != j.account || !bc::same(e->id, id, 32) || e->amount != amount) return bb::NOT_COMMITTED;
    after = e->after;
  } else {
  const auto* r = auth::receipt_at(st, j.position);
  uint8_t req_id[32];
  if (!r || r->account != j.account || !is_applied_withdraw(*r) || !withdraw_receipt_id(*r, req_id) ||
      !bc::same(req_id, id, 32) || r->result.trade.notional != amount || !amount) return bb::NOT_COMMITTED;
  uint64_t later = 0;
  for (uint64_t q = j.position; q < st.market.executed;) {
    ++q;
    const auto* x = auth::receipt_at(st, q);
    if (!x) return bb::TOO_OLD;
    if (x->account == j.account && is_applied_withdraw(*x)) later += x->result.trade.notional;
  }
  const uint64_t sent = st.market.accounts[j.account].sent;
  if (later > sent || sent - later < amount) return bb::NOT_COMMITTED;
  after = sent - later;
  }
  // The account's immutable bridge recipient (never moves on ROOT_CHANGE).
  uint8_t who[32];
  if (!::bridge_recipient_of(st, genesis, config, j.account, who)) return bb::NOT_COMMITTED;
  const uint8_t domain[] = TC_BRIDGE_RELEASE_DOMAIN;
  uint8_t* m = j.message; uint32_t at = 0;
  for (uint32_t i = 0; i + 1 < sizeof(domain); ++i) m[at++] = domain[i];
  for (uint32_t i = 0; i < 32; ++i) m[at++] = config[32 + i];   // program
  for (uint32_t i = 0; i < 32; ++i) m[at++] = config[64 + i];   // mint
  for (uint32_t i = 0; i < 32; ++i) m[at++] = who[i];
  bc::wr64(m + at, after); at += 8; bc::wr64(m + at, amount); at += 8;
  for (uint32_t i = 0; i < 32; ++i) m[at++] = j.destination[i];
  bc::wr64(m + at, j.set_version); at += 8;
  j.message_length = at; j.total = after; j.amount = amount; j.purpose = bb::BRIDGE_RELEASE;
  return bb::OK;
}
__device__ auth::Parsed parsed;

// The scan's view of the committed state (core_b_bridge_facts.cuh).
template<typename St> struct ScanView {
  const St& st;
  __device__ const auth::Receipt* at(uint64_t p) const { return auth::receipt_at(st, p); }
  __device__ bool withdraw(const auth::Receipt& r) const { return is_applied_withdraw(r); }
  // A paired withdraw's request id (auth.cuh backup_cash_table) lives as long as its receipt: a miss is not a gap.
  __device__ bool id(const auth::Receipt& r, uint8_t out[32]) const { return withdraw_receipt_id(r, out); }
  __device__ uint32_t account(const auth::Receipt& r) const { return r.account; }
  __device__ uint64_t amount(const auth::Receipt& r) const { return r.result.trade.notional; }
  __device__ uint64_t sent(uint32_t a) const { return st.market.accounts[a].sent; }
  __device__ uint32_t accounts() const { return runtime::ROOTS; }
};

// Every applied withdraw committed after `scanned` queued with its total after it (bf::scan), then a withdraw fact
// for each queued one, in order, into free fact slots; the rest wait in the queue for the next turn.
template<typename St, typename G>
__device__ void write_facts(const St& st, const G& genesis) {
  ++fact_counts[2];
  // A faucet deposit's receipt has a withdraw's outcome: no facts in a faucet genesis (releases refuse it too).
  if (st.market.test_faucet) { scanned = st.market.executed; return; }
  const uint64_t gaps = scan_counts.gaps;
  bf::scan(ScanView<St>{st}, st.market.executed, scanned, fact_queue, tally_stamp, tally_run, tally_pass, scan_counts);
  fact_counts[1] += scan_counts.gaps - gaps;
  while (fact_queue.head < fact_queue.tail) {
    const bf::Pending& e = fact_queue.e[fact_queue.head % bf::QUEUE];
    bb::Job* slot = nullptr;
    uint32_t index = 0;
    for (uint32_t s = bb::SLOTS - bb::FACT_SLOTS; s < bb::SLOTS && !slot; ++s)
      if (bb::load_state(board->jobs[s]) == bb::FREE) { slot = &board->jobs[s]; index = s; }
    if (!slot) return;
    const uint8_t domain[32] = TC_BRIDGE_FACT_DOMAIN;
    // Written in device memory and given as the slot's verdict (the ordering module signs only a verdict).
    work = {};
    uint8_t* m = work.message;
    for (uint32_t i = 0; i < 32; ++i) { m[i] = domain[i]; m[32 + i] = auth::signing_chain(genesis.id)[i]; m[72 + i] = e.id[i]; }
    bc::wr32(m + 64, MARKET); bc::wr32(m + 68, e.account);
    bc::wr64(m + 104, e.amount); bc::wr64(m + 112, e.after); bc::wr64(m + 120, e.position);
    work.message_length = bb::FACT_BYTES; work.purpose = bb::BRIDGE_FACT; work.total = e.after; work.amount = e.amount;
    withdraw_verdict(index);
    give(index, *slot);
    slot->kind = bb::FACT; slot->account = e.account; slot->length = 0; slot->position = e.position; slot->status = bb::OK;
    bb::publish_state(*slot, bb::CHECKED);
    ++fact_counts[0];
    ++fact_queue.head;
  }
}
#if TC_MARKET_TRANSFER
// A transfer fact (184 bytes, xfer::fact; the shared-USDC spec) for every accepted TRANSFER_OUT committed
// after `transfer_scanned`, in order, into free fact slots, on a cursor of its own beside the withdraws' queue
// (write_facts): a transfer touches no `sent` total, so neither kind waits on the other. Stops at the first transfer
// with no free slot or no readable cash record (auth.cuh cash_record), to go on from there next turn. A position no
// longer in the receipt ring is a gap: the host re-attests that lane's facts from its journal
// (tc_live_sink_transfer_recover).
template<typename St>
__device__ void write_transfer_facts(const St& st) {
  while (transfer_scanned < st.market.executed) {
    const uint64_t q = transfer_scanned + 1;
    const auto* r = auth::receipt_at(st, q);
    if (!r) { transfer_scanned = q; continue; }       // a gap (write_facts' scan counts it)
    if (!(r->result.kind == auth::CASH && r->cash_op == OP_TRANSFER_OUT &&
          r->result.trade.status == STATUS_ACCEPTED && r->result.trade.notional)) { transfer_scanned = q; continue; }
    bb::Job* slot = nullptr;
    uint32_t index = 0;
    for (uint32_t s = bb::SLOTS - bb::FACT_SLOTS; s < bb::SLOTS && !slot; ++s)
      if (bb::load_state(board->jobs[s]) == bb::FREE) { slot = &board->jobs[s]; index = s; }
    if (!slot) return;
    const auto* meta = auth::cash_record(*r);
    if (!meta) return;
    auto* x = xfer::section(st.market); unsigned d = xfer::peer(x, uint32_t(meta->dest));
    if (d == xfer::count || d == xfer::self) return;
    work = {}; work.amount = r->result.trade.notional;
    xfer::fact(work.message, x, d, r->account, uint32_t(meta->dest >> 32), meta->seq, work.amount,
               ((unsigned __int128)meta->after_hi << 64) | meta->after_lo, meta->cash_id, meta->open_tag);
    work.message_length = xfer::FACT_BYTES; work.purpose = bb::BRIDGE_TRANSFER_FACT;
    withdraw_verdict(index); give(index, *slot);
    slot->kind = bb::TRANSFER_FACT; slot->account = r->account; slot->length = 0; slot->position = q; slot->status = bb::OK;
    bb::publish_state(*slot, bb::CHECKED); ++fact_counts[0]; transfer_scanned = q;
  }
}
#endif
} // namespace tc::bridge_sink

// The board and the configuration (chain id, program, mint: 96 bytes), once, before the first job. A null board
// with a null config reads back the board's size. out: [configured, board bytes, hot keys loaded, the verdicts'
// device address (for tc_term_bridge_attach)].
extern "C" __global__ void tc_live_sink_bridge_config(tc::bridge_board::Board* target, const uint8_t* bytes, uint64_t* out
#if TC_MARKET_TRANSFER
                                                      ,uint64_t board_bytes
#endif
                                                      ) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace tc::bridge_sink;
#if TC_MARKET_TRANSFER
  if (target && (transfer_journal::replay_only || board_bytes!=sizeof(bb::Board))) { out[0]=0; return; }
  out[7]=MAX_TRANSFER_MARKETS; out[4]=bb::VERSION; out[5]=sizeof(bb::Verdict); out[6]=reinterpret_cast<uint64_t>(&registry);
#endif
  if (target && bytes && !configured) {
#if TC_MARKET_TRANSFER
    auto* x=xfer::section(live_committed(validator).market);
    if (target->version!=bb::VERSION || target->slots!=bb::SLOTS || !opening_checked || local.error ||
        !bc::same(bytes,xfer::lane(x,xfer::self)+8,32) || !bc::same(bytes+32,xfer::custody+32,64)) {
      out[0]=0; return;
    }
    registry.count=xfer::count; __builtin_memcpy(registry.keys,xfer::roster,128);
    for (unsigned i=0;i<xfer::count;++i) __builtin_memcpy(registry.peers[i],xfer::lane(x,i),40);
#endif
    for (uint32_t i = 0; i < bb::CONFIG_BYTES; ++i) config[i] = bytes[i];
    board = target; configured = 1;
    // Facts from here on: the board attaches before the term takes any withdraw (the driver's first turn).
    scanned = live_committed(validator).market.executed;
#if TC_MARKET_TRANSFER
    transfer_scanned = scanned;
#endif
  }
  out[0] = configured; out[1] = sizeof(bb::Board); out[2] = tc::bridge_chain::hot_count;
  out[3] = reinterpret_cast<uint64_t>(&verdicts);
}
// One pass over the board (see the header). out (optional): [checked, refused, kind-12 counts 0..3].
// at_end: the term has ended and the sink is idle (the driver's last turns, BoardHost.finish, before the state export):
// the committed state is then the term's last, the one the export reads and the validators agree on, so the last
// withdraws' facts are written from it even when private mode left no public bank. Mid-term (at_end 0) a private
// validator's committed state may be speculative and only the public bank is read.
extern "C" __global__ void tc_live_sink_bridge_turn(uint64_t* out, uint32_t at_end) {
  if (blockIdx.x || threadIdx.x) return;
  using namespace tc::bridge_sink;
  uint64_t checked = 0, refused = 0;
  if (configured && board && !local.error) {
    const auto* pmark = local.private_mode ? public_mark() : nullptr;
    const bool public_bank = pmark && pmark->bank < LIVE_STATE_BANKS;
#if TC_MARKET_TRANSFER
    const bool available = !local.private_mode || public_bank;
#else
    const bool available = !local.private_mode || public_bank || at_end;
#endif
    const auto& st = public_bank ? live_bank(validator, pmark->bank) : live_committed(validator);
    const auto& genesis = actor_genesis(validator);
    for (uint32_t s = 0; s < bb::SLOTS - bb::FACT_SLOTS; ++s) {
      auto& j = board->jobs[s];
      if (bb::load_state(j) != bb::POSTED) continue;
      __threadfence_system();
      uint32_t status = bb::OK;
      withdraw_verdict(s);
      if (!available) status = bb::NO_STATE;
      else if (!take(j) || work.account >= runtime::ROOTS) status = bb::BAD_JOB;
      else if (work.kind == bb::OBSERVE) status = observe(work, st, genesis);
#if TC_MARKET_TRANSFER
      else if (work.kind==bb::OBSERVE_TRANSFER) status=observe_transfer(work,st,genesis);
#endif
      else if (work.kind == bb::RELEASE) status = release(work, st, genesis, parsed);
      else status = bb::BAD_JOB;
      if (status == bb::OK) give(s, j);
      j.status = status;
      bb::publish_state(j, status == bb::OK ? bb::CHECKED : bb::REFUSED);
      ++(status == bb::OK ? checked : refused);
    }
    if (available) {
      write_facts(st, genesis);
#if TC_MARKET_TRANSFER
      if (!st.market.test_faucet) write_transfer_facts(st);
#endif
    }
    ++board->sink_turns;
  }
  if (out) {
    out[0] = checked; out[1] = refused;
    for (uint32_t i = 0; i < 4; ++i) out[2 + i] = tc::bridge_chain::counts[i];
    for (uint32_t i = 0; i < 3; ++i) out[6 + i] = fact_counts[i];
    out[9] = scanned;
  }
}

// The slots opened in this term (keyless at the term's genesis, keyed in the committed state: an OPEN installed
// their keys; earlier terms' are genesis roots by now), for the validator's own observer: a deposit names its account by the key's
// recipient (bridge_validators.Observer), and the genesis roots alone miss an account opened in the running term.
// The sink's execution stream launches it between turns (the state tc_live_sink_bridge_turn reads), one block.
// `known`: how many the host holds already; the set only grows within a term, so when the count is the same the
// keys are not written again. out (the host's mapped memory): out[1 .. ] min(K, capacity) slots of
// OPENED_WORDS words (account, its 897-byte key little-endian, zero padded: tc_live_sink_authority's layout), in
// no set order, then out[0] = K last (UINT64_MAX: no committed state to read).
extern "C" __global__ void tc_live_sink_bridge_opened(uint64_t* out, uint64_t capacity, uint64_t known) {
  if (blockIdx.x) return;
  __shared__ unsigned long long count;
  const auto* pmark = local.private_mode ? public_mark() : nullptr;
  const bool available = !local.error && (!local.private_mode || (pmark && pmark->bank < LIVE_STATE_BANKS));
  if (threadIdx.x == 0) count = 0;
  __syncthreads();
  if (available) {
    const auto& st = pmark ? live_bank(validator, pmark->bank) : live_committed(validator);
    for (uint32_t i = threadIdx.x; i < tc::auth::opened_key_count; i += blockDim.x) {
      const auto& entry = tc::auth::opened_keys_pool[i];
      const auto a = entry.account;
      if (a < runtime::ROOTS && !st.roots[a].keyed && tc::auth::root_keyed(st, a) && entry.tag) atomicAdd(&count, 1ull);
    }
    __syncthreads();
    if (count != known) {
      __syncthreads();
      if (threadIdx.x == 0) count = 0;
      __syncthreads();
      for (uint32_t k = threadIdx.x; k < tc::auth::opened_key_count; k += blockDim.x) {
        const auto& entry = tc::auth::opened_keys_pool[k];
        const auto a = entry.account;
        if (a >= runtime::ROOTS || st.roots[a].keyed || !tc::auth::root_keyed(st, a) || !entry.tag) continue;
        // Always the original opening key (opened_keys), even if a ROOT_CHANGE ran later in this term.
        const uint8_t* key = entry.key;
        const unsigned long long i = atomicAdd(&count, 1ull);
        if (i >= capacity) continue;
        uint64_t* o = out + 1 + i * OPENED_WORDS;
        o[0] = a;
        for (uint32_t w = 0; w + 1 < OPENED_WORDS; ++w) {
          uint64_t v = 0;
          for (uint32_t b = 0; b < 8 && 8 * w + b < crypto::falcon::PUBLIC_BYTES; ++b) v |= uint64_t(key[8 * w + b]) << (8 * b);
          o[1 + w] = v;
        }
      }
      __threadfence_system();  // this thread's slots reach the host before the count
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(out) = available ? uint64_t(count) : UINT64_MAX;
    __threadfence_system();
  }
}

#if TC_MARKET_TRANSFER
namespace tc::bridge_sink {
struct Recovery {
  uint32_t active, peer, source_account;
  uint64_t next, target, position;
  unsigned __int128 atoms, target_atoms;
  uint8_t first[xfer::FACT_BYTES], tip[32], target_tip[32];
};
__device__ Recovery recovery[xfer::CAP];

// Re-attest a fact after eviction or rollover. The host supplies only preimages.
// START pins the certified end of the lane; CONTINUE consumes more 256-byte records.
// A full publication board leaves the verified proof ready for a zero-record retry.
extern "C" __global__ void tc_live_sink_transfer_recover(uint32_t peer,uint32_t start,const transfer_journal::Record* rows,
                                                         uint32_t count,uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=bb::BAD_FACT; out[1]=0;
  if (!configured || local.error || peer>=xfer::count || peer==xfer::self || (count && !rows)) return;
  auto& p=recovery[peer];
  if (start) {
    p.active=0;
    const auto* mark=local.private_mode ? public_mark() : nullptr;
    if (!count || (local.private_mode && (!mark || mark->bank>=LIVE_STATE_BANKS))) return;
    const auto& st=mark ? live_bank(validator,mark->bank) : live_committed(validator);
    auto* x=xfer::section(st.market); const auto& r=rows[0];
    const auto* f=r.fact;
    unsigned d=xfer::peer(x,bc::rd32(f+100));
    if (d!=peer || !r.position) return;
    p.position=r.position;
    auto* l=xfer::lane(x,d);
    p.target=bc::rd64(l+40); p.target_atoms=xfer::wide(l+56);
    __builtin_memcpy(p.target_tip,l+88,32); __builtin_memcpy(p.tip,r.old_tip,32);
    __builtin_memcpy(p.first,f,xfer::FACT_BYTES); p.peer=d; p.next=bc::rd64(f+112);
    if (!p.next || p.next>p.target || xfer::wide(f+128)<bc::rd64(f+120)) return;
    p.atoms=xfer::wide(f+128)-bc::rd64(f+120); p.source_account=bc::rd32(f+104); p.active=1;
  }
  if (!p.active) return;
  const uint8_t domain[32]="amoeba/xfer/fact/v1";
  for (unsigned i=0;i<count;++i) {
    const auto& r=rows[i]; const auto* f=r.fact;
    uint64_t seq=bc::rd64(f+112), amount=bc::rd64(f+120);
    if (p.active!=1 || !amount || amount>CO_TOTAL_MAX || seq!=p.next || seq>p.target ||
        !bc::same(f,domain,32) || !bc::same(f+32,registry.peers[xfer::self]+8,32) ||
        !bc::same(f+64,registry.peers[p.peer]+8,32) || bc::rd32(f+96)!=MARKET ||
        bc::rd32(f+100)!=bc::rd32(registry.peers[p.peer]) || bc::rd32(f+104)>=runtime::ROOTS ||
        bc::rd32(f+108)>=bc::rd32(registry.peers[p.peer]+4) || !bc::same(p.tip,r.old_tip,32) ||
        xfer::wide(f+128)<p.atoms || xfer::wide(f+128)-p.atoms!=amount) { p.active=0; return; }
    transfer_journal::link(p.tip,f,p.tip); p.atoms+=amount;
    if (seq==p.target) p.active=2; else ++p.next;
  }
  if (p.active==1) { out[0]=bb::OK; out[1]=p.target; return; }
  if (p.atoms!=p.target_atoms || !bc::same(p.tip,p.target_tip,32)) { p.active=0; return; }
  for (unsigned i=bb::SLOTS-bb::FACT_SLOTS;i<bb::SLOTS;++i) {
    auto& j=board->jobs[i]; if (bb::load_state(j)!=bb::FREE) continue;
    withdraw_verdict(i); work={}; __builtin_memcpy(work.message,p.first,xfer::FACT_BYTES);
    work.message_length=xfer::FACT_BYTES; work.purpose=bb::BRIDGE_TRANSFER_FACT; work.amount=bc::rd64(p.first+120);
    give(i,j); j.kind=bb::TRANSFER_FACT; j.account=p.source_account; j.position=p.position;  // host checks this hint against the verified committed segment
    j.length=0; j.status=bb::OK;
    bb::publish_state(j,bb::CHECKED); p.active=0; out[0]=bb::OK; return;
  }
  out[0]=bb::OK; out[1]=p.target; // retry publication after the host collects the full board
}
}
#endif

// The keys waiting to open keyless slots (security review finding 5): every complete pending KEY
// pair of a keyless slot in the committed state (the state tc_live_sink_bridge_turn reads), for the validator's own
// observer, which names an opening deposit's slot by the key's recipient (bridge_validators.Observer) and posts its
// job with the key's hash (observe: opening_recipient checks it again). The sink's execution stream launches it
// between turns, one block. out (the host's mapped memory): out[1 .. ] min(P, capacity) entries of PENDING_WORDS words
// (account, the position of the pair's first part, the 897-byte key little-endian, zero padded), in no set order,
// then out[0] = P last (UINT64_MAX: no committed state to read). Pending pairs come and go: read whole each time.
constexpr uint64_t PENDING_WORDS = 2 + (crypto::falcon::PUBLIC_BYTES + 7) / 8;
extern "C" __global__ void tc_live_sink_bridge_pending(uint64_t* out, uint64_t capacity) {
  if (blockIdx.x) return;
  __shared__ unsigned long long count;
  const auto* pmark = local.private_mode ? public_mark() : nullptr;
  const bool available = !local.error && (!local.private_mode || (pmark && pmark->bank < LIVE_STATE_BANKS));
  if (threadIdx.x == 0) count = 0;
  __syncthreads();
  if (available) {
    const auto& st = pmark ? live_bank(validator, pmark->bank) : live_committed(validator);
    for (uint32_t i = threadIdx.x; i < tc::auth::PENDING_KEYS; i += blockDim.x) {
      const auto& e = st.pending[i];
      if (!e.at || e.have != 3 || e.slot >= runtime::ROOTS || tc::auth::root_keyed(st, e.slot)) continue;
      const unsigned long long n = atomicAdd(&count, 1ull);
      if (n >= capacity) continue;
      uint64_t* o = out + 1 + n * PENDING_WORDS;
      o[0] = e.slot; o[1] = e.at;
      const uint8_t* key = &e.part[0][0];
      for (uint32_t w = 0; w + 2 < PENDING_WORDS; ++w) {
        uint64_t v = 0;
        for (uint32_t b = 0; b < 8 && 8 * w + b < crypto::falcon::PUBLIC_BYTES; ++b) v |= uint64_t(key[8 * w + b]) << (8 * b);
        o[2 + w] = v;
      }
    }
    __threadfence_system();  // this thread's entries reach the host before the count
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(out) = available ? uint64_t(count) : UINT64_MAX;
    __threadfence_system();
  }
}
