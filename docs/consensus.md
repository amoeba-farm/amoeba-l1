# Agreement (consensus)

This document describes how Amoeba L1 validators agree on the order of requests, as the production code does it.
It also names the designs that exist in the source tree but do not run in production. Where a statement is a
reading or an argument rather than something the code enforces line by line, it says so.

## Status labels

| Label | Meaning |
|---|---|
| **Production** | Compiled into the production bundle and exercised on the production path |
| **Built, not in production** | Code exists in the tree (sometimes compiled in), but the production path never calls it or a switch keeps it off |
| **Designed** | Written down, possibly modelled, no production code |
| **Absent** | Neither built nor designed in usable detail |

Self-tests, model checks and stand-in runs are evidence that a rule was exercised. None of them is a proof.

## Summary

| Topic | Status | Short answer |
|---|---|---|
| Ordering rule | Production | One fixed leader per term proposes ranges. Validators vote PREPARE, then COMMIT, on prefixes of a hash-linked range chain |
| Vote signatures | Production | Ed25519 "hot keys", one per validator per term, each granted by the validator's Falcon-512 root key |
| Certificates | Production | Individual signatures from validators whose weight reaches the quorum, `W - floor((W - 1) / 3)` |
| Finality of order | Production | A verified COMMIT certificate. Execution happens only after it |
| Finality of results | Production | A result certificate: a quorum's hot-key signatures over the executed state root and receipt root |
| Leader change inside a term | Absent on the production path | The leader is fixed. If it fails, the term ends |
| Term change | Production (host-driven) | The host service ends a term and opens the next from the validators' exports. The next term's cards check a quorum-signed term-end statement before they execute anything |
| In-protocol view change (promise / report / install) | Built, not in production | Functions and self-tests exist. No production path calls them |
| Chained (three-chain) HotStuff | Built, not in production | Compiled out (`TC_CORE_B_CHAIN` is 0) |
| Vote durability | Production | Memory only. The vote record is written to a process-memory ring before the vote is signed. A background thread copies it to a file. No disk on the voting path |
| Restart inside a term | Absent | A validator that loses its process does not rejoin the running term. It rejoins at the next term |
| Agreed node time | Built, not in production | `TC_NODE_TIME` is 0. Production consensus statements carry no time |

## Where the code is

All protocol decisions run in GPU kernels. Host code moves bytes, writes files in the background and decides when
a term starts and ends.

| Piece | Files and symbols |
|---|---|
| Range chain, votes, quorum, vote-state transitions | `core_b_term_prefix.cuh`: `TermRange`, `TermAnchor`, `term_range_name`, `term_vote_message`, `term_quorum`, `term_verify_prefix`, `term_prepare_intent`, `term_commit_intent`, `term_prepare_ack`, `term_commit_ack` |
| Wire formats | `core_b_term_wire.cuh`: `put_proposal`, `take_proposal`, `put_vote`, `decode_vote`, `put_proof`, `read_proof` |
| Certificate formation | `core_b_term_frontier.cuh`: `retain_verified`, `highest` |
| Certificate verification on the card | `core_b_term_verify.cuh`: `term_verify_prefix_block` |
| Vote journal record | `core_b_term_journal.cuh`, `journal.cuh` |
| The live pipeline (proposal, staging, voting, applying certificates) | `core_b_term_stream_fixture.cuh`: `offer`, `data`, `dispatch_frame`, `stage`, `apply`, `apply_checked`, `certify`, `finish_wal_ack` |
| Memory-only vote ring | `core_b_native_wal.cuh`: `nd_offer`, `nd_ack`, `ring_slot`; host writer `nodisk_vote.c` |
| Loss and repair inside a term | `core_b_term_recovery_fixture.cuh` (`recovery` namespace) |
| Result certificates, term-end statement | `core_b_result_certificate.cuh`: `result_cert`, `tc_term_end_sign` |
| Hot keys and grants | `hot_key.cuh`: `hot_derive`, `hot_statement`, `accept_hot_grant`, `bind_grants`; `key_holder.cu` |
| Opening check of a new term | `core_b_live_sink.cu`: `tc_live_sink_check_opening` (`term_end` namespace) |
| Term supervisor (host) | `service.py` (`Chain`), `service_state.py` (`recovery_verdict`, `checkpoint_verdict`), `genesis.py` |

The file `core_b_term_bridge_selftest.cu` is the root of the production ordering module despite its name. With
`TC_CB_TERM_STREAM_FIXTURE` set it includes the live pipeline above.

## Terms used

- **Validator.** One of the `N = 4` committee members. Each runs one process per market on one GPU.
- **Committee.** The validators, their Falcon-512 public keys and their weights, fixed by a term's genesis.
- **Weight, total `W`, quorum `q`.** Each validator has a positive integer weight. `q = W - floor((W - 1) / 3)`.
  The production profile uses weights 1, 1, 1, 1, so `W = 4` and `q = 3`. The code tolerates Byzantine weight
  `f` whenever `2q - W > f`: here `f = 1`, one validator.
- **Genesis id.** A hash that binds the committee configuration and every validator's hot-key grant (below).
  Every signed statement in this document includes it.
- **Term.** The word has two senses in the code.
  - The *service term*: one run of the pipeline under one genesis. The host starts a new genesis for each.
  - The *card term number* inside a run. It is always 1 on the production path (`take_proposal(..., 1, ...)`,
    `stage()` refuses any other `installed` term).
  This document says "term" for the service term.
- **Leader.** The validator that proposes. It is `(installed - 1) mod N`, which is validator 0 in every term.
- **Range.** A contiguous run of stream positions `[begin, end)` whose request bytes the leader has fixed.
- **Anchor.** The name of the chain after a range: `(term, position = end, id)`. The base anchor of a term has
  term 0, position 0 and id = the term's genesis id.
- **Prefix.** An anchor together with every range before it.

## Keys

| Key | Scheme | Lives | Signs |
|---|---|---|---|
| Validator root | Falcon-512, deterministic "det512" encoding (public key 897 bytes, signatures up to 713 bytes; `falcon_verify.cuh`) | A long-lived key-holder process. In production the holder moves the secret into GPU memory and erases host copies (`validator_keys.py`, `key_holder.cu`) | Hot-key grants |
| Hot key | Ed25519 | GPU memory of the term's validator process only | Proposals, PREPARE and COMMIT votes, result votes, term-end statements, and some application messages under their own domains |
| Identity key | SLH-DSA-SHA2-128s (public key 32 bytes) | GPU memory of the key holder | Term-end statements only (`tc_key_holder_slh_sign` refuses anything else) |

**Hot-key derivation.** `hot_derive`: `seed = SHA-256("amoeba/tensor/hot-key/v1" || configuration || validator u32 ||
Falcon private key)`, then the Ed25519 key pair from `seed`. Domains in this document are ASCII strings
zero-padded to 32 bytes, and integers are little-endian, unless stated otherwise. The configuration differs for
every term, so every term has new hot keys.

**Grant.** The validator's Falcon root signs the 108-byte statement (`hot_statement`):

```
"amoeba/tensor/hot-grant/v1" (32) || configuration (32) || validator u32 || hot public key (32) || purposes u64
```

`purposes` is a bit set: 1 receipts, 2 votes. Production grants both (3). `accept_hot_grant` checks the Falcon
signature, that the key is a canonical point of prime order and that no other validator holds it. It then sets
`grant_id = SHA-256("amoeba/tensor/vote-grant-id/v1" || statement)`.

**Genesis id** (`bind_grants`):

```
SHA-256("amoeba/tensor/genesis/v2" || configuration || N u32 || grant_id[0] || ... || grant_id[N-1])
```

A grant may be absent (all zero bytes). That validator sits the term out and has grant id zero. The granted weight
must still reach the quorum, or the genesis is refused (`accept_hot_grants`).

**One issue per configuration.** The key holder gives a term's driver the Falcon secret once per configuration
(`validator_keys.py`, op `issue`). The driver derives the hot key on its GPU. A process that dies therefore cannot
be replaced by another process signing with the same hot key in the same term. This is the property vote safety
relies on in place of durable vote state (see "Durability of votes"). The holder enforces it in host software.

## Objects and byte formats

### Range name (anchor id)

`term_range_name`:

```
id = SHA-256("amoeba/tensor/term-range/v1" || genesis (32) || market u32 || term u64
             || begin u64 || end u64 || parent (32) || orders (32))
anchor = (term, position = end, id)
```

It refuses term 0 or `2^64 - 1`, `end <= begin`, `end = 2^64 - 1`, and an all-zero `parent` or `orders`.
`term_range_follows(previous, range)` requires `range.term >= previous.term`, `range.begin == previous.position` and
`range.parent == previous.id`. The anchor id therefore binds every earlier range back to the genesis.

`orders` is the range's **order root**: the root of a binary hash tree over one leaf per request record, in
position order. Each leaf is `SHA-256("amoeba/tensor/request-body/f1" || u32 length || record bytes)`
(`proposal_fragments.cuh` `body_leaf`). Interior nodes are `SHA-256("amoeba/tensor/merkle-node/v2" || left || right)`.
The tree is built level by level, with an unpaired last node carried up (`wire_tree`). This gives the RFC 6962
tree shape. An empty tree is `SHA-256("amoeba/tensor/merkle-empty/v2")`.

### Signed statement (156 bytes)

Proposals and votes sign the same layout (`term_vote_message`):

| Offset | Bytes | Field |
|---|---|---|
| 0 | 32 | `"amoeba/tensor/term-vote/v1"` |
| 32 | 32 | genesis id |
| 64 | 32 | signer's grant id |
| 96 | 4 | market |
| 100 | 4 | signer |
| 104 | 4 | phase: 1 PREPARE, 2 COMMIT, 3 PROPOSE |
| 108 | 8 | anchor term |
| 116 | 8 | anchor position |
| 124 | 32 | anchor id |

The signature is Ed25519 under the signer's hot key. Verification (`term_verify_vote`) requires the signer's grant
to include the votes purpose.

### Wire messages (`core_b_term_wire.cuh`)

Every message starts with a 108-byte header:

```
"TC/term-wire/v1\0" (16) || genesis (32) || market u32 || kind u32 || phase u32
|| target term u64 || target position u64 || target id (32)
```

Kinds: 1 VOTE, 2 CERTIFICATE, 3 PROPOSAL, 4 REPORT. A range on the wire is 80 bytes: `begin u64 || end u64 ||
parent (32) || orders (32)`. Its term is the header's target term.

| Message | Layout after the header | Size |
|---|---|---|
| PROPOSAL (phase PROPOSE) | `count u32`, `count` ranges, leader signature (64) over the target | `108 + 4 + 80·count + 64`. Production sends `count = 1` and followers refuse any other count |
| VOTE (PREPARE or COMMIT) | `signer u32`, signature (64) | 176 |
| CERTIFICATE | `signers u64` (bit mask), `count u32`, then for each signer in ascending order `signed_index u32` and signature (64), then `count` ranges | `108 + 12 + 68·signers + 80·count` |

A **prefix certificate** names a target anchor and a path of `count <= 16` ranges above it (`TERM_PROOF_RANGES`).
Signer `i` signed the statement for the anchor at `signed_index[i]` on that path, where 0 is the target. The
encoder and decoder require the largest `signed_index` to equal `count`, so every range in the path is used.
`term_verify_prefix` (and its block-parallel form `term_verify_prefix_block`) rebuilds the anchors along the path
from the target, checks each signer's signature at its own anchor, and requires the signers' weight to reach `q`.
A certificate can therefore combine votes for different positions of one chain. It certifies the lowest of them,
the target.

## The protocol inside a term

### Leader

The leader assigns request positions in arrival order (see `receipts.md`, "Arrival sequencing"). It closes a range
and computes its order root from the bytes it placed. It extends the anchor chain and publishes one PROPOSAL per
range to the other validators and to an observer endpoint (`offer`). It publishes range `k` only while
`published - verified_commit < flight_limit`. The production flight limit is 11 (`TC_TERM_TEST_FLIGHT`; the code
maximum is `MAX_FLIGHT = 11`). The leader's own proposal goes through the same decoder and checks as any other
(`dispatch_frame`).

### What a validator checks before PREPARE

For range `k` (`data`, `stage`, `term_prepare_extension`):

1. The proposal is from the leader, carries a valid leader signature on its target, and its one-range path
   starts at the anchor this validator already holds for `k` (`take_proposal`). A proposal for a later range is
   not taken yet: it is counted, and recovery asks for the missing ones.
2. If a second validly signed proposal arrives for a held position with a different target, it is refused and
   counted (`recovery::equivocations`). Nothing derived from it is kept or signed.
3. The validator holds the complete body of the range, every record has a valid layout, and the order root it
   recomputes from those bytes equals the proposal's `orders` (`term_body::acquire`, `term_body::seal`).
4. The body has been acknowledged locally (`prepare_after_archive`; in production the acknowledgement is the
   card's own "held ack", not a disk write).

A validator does **not** check request signatures, nonces or duplicates before voting. Every validator checks all
of them during execution, deterministically. A request that fails is placed and refused with a reason, and changes
no state.

### PREPARE

`stage()` extends the validator's prepared tip over contiguous ready ranges, at most 16 at a time (policy
`maximal`, which the service selects). `term_prepare_ack` accepts the new tip only if it extends the current
`prepared` anchor to a higher position. An honest validator's PREPARE votes therefore all lie on one chain, its own.
The record is journaled (below), then the PREPARE vote is signed for the new tip and sent to the leader.

### PREPARE certificate

The leader keeps the newest verified share of each signer per phase (`term_frontier::retain_verified`). An older or
repeated share adds nothing. `term_frontier::highest` finds the highest anchor on the leader's current window such
that the signers at or above it reach `q`, and builds a prefix certificate for it. The leader sends the
certificate to all validators and the observer. It also verifies its own certificate on its own GPU before using it
(`check_local_certificates`).

### COMMIT

When a validator has verified a PREPARE certificate for anchor `a`, with `locked < a <= prepared`, it
journals a COMMIT record and signs COMMIT for `a` (`term_commit_intent`, `term_commit_ack`). The record contains
the PREPARE certificate. `locked` moves to `a`.

### COMMIT certificate and commit

The leader forms COMMIT certificates the same way. A validator applies a verified COMMIT certificate for range
`k` only if it also holds the bodies of every range up to `k` (`apply`: `k <= live.seen`). The validator then
hands the ranges to its execution module (`live_source::publish`). Certificates may also arrive forwarded by any
validator (recovery mode 2). They are verified in full whoever sends them, and an invalid one is dropped and
counted, never applied.

### Two optimisations that do not change the rule

- The leader may stage execution of a range covered by a verified COMMIT certificate while its own body
  acknowledgement is still finishing (`stage_commit_execution`). Its consensus cursor and client replies still
  wait.
- Validators 2 and 3 may exchange copies of their PREPARE votes and form a PREPARE certificate themselves when
  their two weights alone reach the quorum (`core_b_peer_prepare_fixture.cuh`). With weights 1, 1, 1, 1 this
  condition is never true, so it is inert in production.

## Safety inside a term

This is an argument from the code's rules. It is not a machine-checked proof of the kernels.

**Assumptions.** Byzantine weight `f` with `2q - W > f`, so any two quorums share honest weight. Honest
validators follow the code. An honest validator's vote state is not lost and resumed: either the process keeps
running, or its hot key is gone for the term (see "Durability of votes"). SHA-256 and Ed25519 are secure.

1. **Each honest validator prepares one chain.** `term_prepare_ack` only moves `prepared` from itself to a
   descendant. Every anchor an honest validator signs PREPARE for lies on that chain.
2. **PREPARE-certified anchors form one chain.** Take two PREPARE certificates with targets `t1` and `t2`. Their
   signer sets share an honest validator `h`. Each certificate shows that `h` signed PREPARE for a descendant of
   its target, so both targets lie on `h`'s single chain. Two anchors on one chain are equal or one is an ancestor
   of the other, because the anchor id binds the parent and positions rise strictly along the chain.
3. **COMMIT-certified anchors lie on that chain.** An honest validator signs COMMIT for `a` only after it verified
   a PREPARE certificate for `a`. A COMMIT certificate for target `c` contains an honest signer who signed COMMIT
   for `c` or a descendant `d` of `c`. Then `d` is PREPARE-certified and `c` is an ancestor of `d`.
4. **No two honest validators commit conflicting ranges.** By (2) and (3), every committed anchor in a term lies
   on one chain. Equal anchors at a position imply equal ranges and equal order roots back to the genesis. Each
   validator executes only bytes whose root it recomputed. So two honest validators that execute position `p`
   execute the same bytes.

Within one term the PREPARE certificate already fixes the chain. The COMMIT phase and the lock exist so that a
term change could carry certified prefixes forward (the unused promise/report/install functions read the lock).
This is our reading of the design. The production term change does not use locks: it uses the committed state
the validators exported.

**Leader equivocation.** A leader can sign two proposals for one position. Followers that saw different ones
vote for different targets. By (2) at most one of them can gather a PREPARE certificate. The leader's
equivocation is counted. Nothing in the code punishes it.

**Liveness is not protected.** A leader that stops proposing, or proposes bodies nobody receives, stalls the
term. There is no timer on the card that replaces it.

## Finality

| Level | Condition | Where |
|---|---|---|
| Ordered and final within the term | This validator verified a COMMIT certificate covering the range and holds its bodies | `apply_checked` (COMMIT branch) |
| Result certified | Validators with weight `>= q` signed the same `(position, node, state root, receipt root)` for the range | `result_cert::evaluate` |
| Client-final | The leader released replies, which it does only after both of the above with its own result in the certificate. A client should still check the certificate itself | `result_cert::reply_ready`, `release_reply_credit` |

**What a COMMIT certificate commits to:** the genesis id (so the committee and its hot keys), the market, the term,
and the exact ranges up to the target, including every range's order root. It does **not** commit to execution
results, state roots, the validity of any request, or any time.

**What a result certificate commits to:** the 204-byte statement (`result_cert::message`):

```
"amoeba/tensor/result-cert/v1" (32) || chain id (32) || term genesis id (32) || market u32
|| position u64 || node (32) || state root (32) || receipt root (32)
```

The chain id is the genesis id of the chain's first term. `node` is the anchor id of the range. A validator signs it
only for a range its execution module executed and whose anchor its ordering module holds (`next_to_sign`). The
execution module runs only ranges handed over with a verified COMMIT certificate. Results are signed in range
order with the hot key (receipts purpose), sent to every other validator, and verified with the prepared hot-key
tables. Votes lost on the wire are asked for again after `ASK_NS` (20,000,000 ns) without a certificate.

**Divergence.** A validator whose own result differs from a certified one marks itself diverged. It then
withholds all further PREPARE and COMMIT votes (`finish_wal_ack`, `withhold_votes`) and signs no further results.
A single differing vote from another validator is only counted.

**Across terms.** Finality across a term boundary depends on the host handover below. In particular, if every
validator loses memory at once (all on one machine that loses power), certified results after the newest
background checkpoint can be lost, and the recovery opens a *new* chain (see "Restart and catch-up").

## Leader change and term change

### Inside a term: none on the production path

The leader is validator 0 for the whole term. The card has no progress timer, no timeout votes and no
view change. If the leader fails, the term cannot continue. If a validator process fails, the launcher stops
the other processes of the term and the host starts the next term.

**Built, not in production.** `core_b_term_prefix.cuh` contains a term-change rule: `term_promise_intent` /
`term_promise_ack` (a durable promise for term `t+1` closes both vote paths), `TermReport` signed under
`"amoeba/tensor/term-report/v1"` (160-byte message) carrying the validator's lock and its PREPARE certificate,
and `term_install_intent` / `term_install_ack`, which pick the highest reported lock as the new base. Only the
self-test `core_b_term_prefix_selftest.cu` calls them. No safety argument for this rule has been checked against
the kernels.

### Between terms: the host supervisor

`service.py` runs terms back to back. A term ends on an operator rollover, on a stop, when a validator fails, or
when a validator that sat out can rejoin.

1. **Close.** The leader's card takes its own placement cursor as the end, so the end is always a range boundary
   it proposed. Followers cut their range chain there. Each validator executes through the end, or until nothing
   more executes, then exports its committed state. The export is checked on the card against the state root of
   the last executed range.
2. **Choose the state** (`service_state.recovery_verdict`, host code). Four identical exports are `agreed`.
   Otherwise the highest position at which validators of quorum weight exported identical states is `recovered`.
   Different states at one position, or a damaged export, mean `mismatch`. No quorum at any position means
   `lost`. Both `mismatch` and `lost` halt the market. The gateway's own replay is only a cross-check, never a
   source.
3. **Term-end statement.** Each validator's card signs, with its hot key, the 232-byte statement
   (`tc_term_end_sign`):

   ```
   "amoeba/tensor/term-end/v1" (32) || chain id (32) || term genesis id (32) || end position u64
   || end node (32) || hash of the next opening (32) || digest of every account's root key (32)
   || digest of the next validator set (32)
   ```

   When the committee has identity keys, each validator's key holder also signs it with SLH-DSA-SHA2-128s under
   the context `"amoeba-l1 validator"`.
4. **Next genesis.** Its network field commits to the market, the term number, the previous genesis id, the end
   anchor (position and node) and the opening's hash (`genesis.py`). A new chain (no previous term) adds a random
   32-byte chain nonce instead.
5. **Opening check on the card** (`tc_live_sink_check_opening`). Before it executes anything, each validator's
   execution module checks:
   - that the opening it loaded hashes to the signed opening hash, and its root keys to the signed digest;
   - that its own configuration's network field commits to that hash, the previous genesis id and the end anchor;
   - that its own committee is the signed next validator set;
   - the previous term's grants against the previous committee's Falcon keys, and that they rebuild the previous
     genesis id;
   - term-end signatures in increasing signer order, by validators of quorum weight under the previous term's hot
     keys;
   - if the proof carries an SLH-DSA trailer (`"SLHSIGS1"`), every SLH-DSA signature in it, which must also reach
     the quorum. The trailer is required only when the opening deprecates a signature scheme.

   Any failure refuses the opening, and the market halts.

What this trusts on the host: that the supervisor runs terms and stops a failed one. It does not have to trust
the host's choice of state: a next term opens only on a state that a quorum of the previous term's validators
signed.

A validator whose key holder lost its key sits the next term out (absent grant). It returns at the following
handover with a new Falcon key. The leader, validator 0, cannot sit out: losing it stops the market.

## Restart and catch-up

**Inside a term (production).** Recovery mode 2 (`core_b_term_recovery_fixture.cuh`):

- A validator that falls behind sends an unsigned STATUS request. The leader re-sends proposals and certificates
  from the bytes it stored when it first sent them, and any validator may serve certificates it applied.
- Nothing re-sent is signed again. Every copy goes through the same checks as the original, and a
  certificate is verified in full whoever forwards it.
- A follower can fetch missing bodies from the leader's body archive.
- The leader answers STATUS at most once per peer per `ANSWER_GAP_NS` (1,000,000 ns).

**No in-term restart.** A validator process that dies does not come back into the running term. Its hot key is
gone and its key holder will not issue that configuration's secret again. The term ends and the next one opens
from the quorum's exports, with the validator back and fresh hot keys.

**Whole-machine loss.** Each validator writes a checkpoint of its committed state in the background, at most every
`TC_TERM_CHECKPOINT_S` seconds (bundle default 10; the production profile refuses 0), with the range's result
certificate when one formed. After a loss of all validators' memory, a plain restart halts the market (`lost`).
The operator can start once with `--recover-checkpoint --reanchor-chain`. `checkpoint_verdict` then takes the newest
checkpoint whose state root the host recomputes and whose result certificate verifies, and the service opens a
**new chain** from it. Decisions after that checkpoint are lost, including ones clients were told were final. This
path is manual, and it is a loss of finality by design.

**Built, not in production.** `core_b_catchup.cuh` (catch-up from a peer's journal, with a chained commit rule
for headers) belongs to the HotStuff actor runtime. The term pipeline includes the header but calls none of it.

## Durability of votes

Production builds the ordering module with `TC_TERM_NODISK=1` and `TC_TERM_NODISK_ISSUED_KEY=1`. Nothing on the
ordering, voting or reply path waits for a disk.

**Vote record.** Every vote, the leader's included, first changes the validator's vote state through a journal
record (`term_journal::prepare` or `commit`). The record is hash-chained (`journal.cuh`):

| Part | Bytes | Content |
|---|---|---|
| Header | 152 | `"amoeba/tensor/journal/v1"` (32), genesis (32), validator u32, market u32, sequence u64, kind u32 (`0x5445524d`), payload length u32, previous record's hash (32), `SHA-256("amoeba/tensor/journal-head/v1" || first 120 bytes)` |
| Payload | 260 + certificate | `"TC/term-jrn/v1"` (16), genesis, market, validator, base anchor, sequence, installed term, promised term, prepared anchor, locked anchor, certificate size u32, the PREPARE certificate of the lock, SHA-256 of all of it |
| Footer | 32 | `SHA-256("amoeba/tensor/journal-hash/v1" || header || payload)` |

Anchors are 48 bytes each: term u64, position u64, id (32).

**Order of operations** (`nd_offer`, `nd_ack`, `finish_wal_ack`):

1. The card copies the record into a ring of 4,096-byte slots in pinned host memory (`u32` length, then the
   record; with the range ring, record `s` goes to slot `(s - 1) mod slots`) and fences.
2. The card acknowledges the record itself, which moves the stable vote state forward.
3. Only then is the vote signed and queued, in the same turn.
4. A background host thread (`nodisk_vote.c`) copies ring slots to a vote file with `RWF_DSYNC` and reads them back.
   The card never reads the file. A slot the card overwrites before the writer copied it is a gap in the file,
   never a wait.

**What makes this safe.** The vote state lives only in the process's memory, and so does the hot key. If the
process dies, both die together, and no process can sign as that validator in that term again (the key holder's
one-issue rule). The vote file is an audit record, not a restart path. This moves the trust that a durable
journal would give onto the key holder (host software): if a holder issued a configuration's secret twice, a
restarted process could sign without its old vote state.

The background body archive works the same way. Four writers, a memory bound (`TC_TERM_NODISK_ARCHIVE_BYTES`,
default 4 GiB), and dropped bodies when the bound is hit, never a wait.

**Built, not in production.** The disk-gated paths (a native vote write-ahead log written with `RWF_DSYNC` before
the vote leaves, `TC_NATIVE_WAL_MASK`; a vote that waits for its own record on disk,
`TC_TERM_LIVE_FLUSH_DURABLE_VOTE`) are compiled in, and the production profile refuses them. A fresh fast key
admitted by the chain itself (`KeyGrant`, key epochs, `hot_switch_gap`) is built in the actor path. The term
pipeline refuses any committee with a key epoch other than 0 (`term_fixed_authority`, `term_verify_prefix_block`).

## Node time

**Not in production.** Production consensus statements (ranges, anchors, votes, certificates, result
certificates) carry no timestamp. The GPU clock readings in the pipeline are used for counters and latency
measurement only.

**Built, not in production.** `TC_NODE_TIME` (default 0) adds a leader-stamped time (milliseconds since the Unix
epoch, UTC) to each HotStuff node, bound into the node id. Voters check it against their host clock with a
tolerance, refuse decreasing times, and hold times too far ahead. It applies to the actor path only.

Market data that needs time (oracle prices and expiry) enters through the oracle services as imported data. That
is outside this document.

## Other designs in the tree

| Design | Status | Note |
|---|---|---|
| Per-market Basic HotStuff with three vote phases, timeouts and new-view reports (`hotstuff.cuh`, `replica.cuh`, `actor.cuh`) | Built, not in production | Compiled into the module through `core_b_term_body.cuh`, never run |
| Falcon-signed votes (`Committee::falcon_votes`), Falcon checkpoint certificates, halt, fallback regime, sunset (`fallback.cuh`, `restart.cuh`) | Built, not in production | `term_fixed_authority` refuses a committee in any of these modes |
| Chained HotStuff, three-chain commit rule with a model check (`TC_CORE_B_CHAIN`, optional two-chain `TC_CORE_B_CHAIN_TWO`) | Built, not in production | Switch is 0 |
| Core B result votes under `"amoeba/tensor/core-b/result/v1"` (176 bytes) and availability promises under `"amoeba/tensor/batch-avail/v1"` | Built, not in production | The term pipeline uses `result-cert/v1` (204 bytes) instead |
| In-term leader replacement (promise, report, install) | Built, not in production | See "Leader change" |
| Durable reservation floors so a restarted process could resume voting | Designed | Rejected in favour of memory-only keys |
| Re-keying through a Falcon regime after every fast key is lost | Designed | Not built. Whole-machine loss uses the manual re-anchor |

## Known limits

- One fixed leader per term. A leader failure stops the market until a new term starts. If the leader's key
  holder loses its key, the next term cannot be built from the signed handover, and the market halts until an
  operator opens a new chain.
- The committee is fixed per term. Changes happen only at a handover, signed by the ending quorum.
- Term handover decisions (when to end, which exports to use, when to halt) are host code. Their output is checked
  on the card, but their availability is not.
- Equivocation is counted, not proven to third parties or punished.
- Followers vote on order without checking request signatures. A leader can fill ranges with invalid requests:
  they are refused at execution and cost throughput, not safety.
