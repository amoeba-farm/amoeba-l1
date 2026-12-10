# Receipts: what a client gets back

This document lists every message a client can receive about its request, what each one proves and what it does
not. It separates what runs in production from designs that exist in the tree but do not run. Agreement itself
(PREPARE and COMMIT certificates, hot keys, term handover) is in `consensus.md`. Terms defined there (range,
anchor, hot key, genesis id, quorum, term) are used here without repeating the definitions.

Status labels are the same as in `consensus.md`: **Production**, **Built, not in production**, **Designed**,
**Absent**.

## Summary

| Message or evidence | Status | Signed? | What it proves |
|---|---|---|---|
| Busy refusal `TC/api-busy/v1` | Production | No | Nothing. A hint to resend |
| Reply rows `TC/api-result/v2` | Production | No | Nothing by themselves. They are released only after commit and a result certificate |
| Result certificate `TC/api-cert/v1` | Production | Yes, a quorum of hot keys | A quorum of validators executed the range named by an anchor and got this state root and receipt root |
| Row proof `TC/api-proof/v1` and `v2`; `v3` for Worm VM v2 rows | Production (`v3` in the VM-on profiles) | No (it hashes to the certified receipt root) | This applied request, with these fills and this outcome, is a leaf under the certified receipt root |
| Arrival order evidence | Absent in production | n/a | Receipt leaves carry arrival number 0 and ring slot 0 |
| Tentative (pre-commit) receipts | Built, not in production | Would be a hot key | n/a in production: clients get nothing before commit |
| Window receipts (one signed head per window) | Built, not in production | Would be a hot key | n/a in production |
| Rolling receipts | Built, not in production | Would be a hot key | n/a in production |
| Client delivery acknowledgement window | Designed (executable model only) | n/a | n/a |

All client messages travel as UDP datagrams. Each starts with a 106-byte frame header (built by `frame` in
`service.py`): a fixed Ethernet, IPv4 and UDP header, then the fragment header `"TC/fragment/v1"`, a 32-byte
message identity and lengths. The payload follows. Payload integers are little-endian. Domains are ASCII,
zero-padded to 32 bytes unless a length is given.

## Submission and arrival sequencing (production)

A client sends its signed request to the market's leader as `"TC/api-order/v1"` (16 bytes) followed by four
`u32` fields (`0, 0, 0, request length`) and the request (`service.py` `submission`). The frame's message identity
is `SHA-256` of the whole request as sent, signature included. Clients can be anywhere: the production build accepts requests from any source
address and answers to the address each came from (`TC_OPEN_CLIENTS=1`).

**How a position is assigned** (`TC_CB_TERM_ARRIVAL`, mixed arrival, close at readiness;
`core_b_external_api_grid_receive.cuh`, `core_b_term_arrival_fixture.cuh`):

1. The leader's GPU takes datagrams off its inbound ring in ring order. Within one lease it assigns stream
   positions by a serial prefix sum over the valid datagrams, and within a datagram in the requests' order. Any
   position or slot field the client supplies is ignored.
2. The leader closes the open range when it can propose it. In production a range closes early only when every
   proposed range is committed and nothing is queued on the receive ring (the range holds 512 rows, or no request
   came for `TC_TERM_RANGE_CLOSE_WAIT_US` = 2,000 µs). Otherwise it fills to its configured width. This affects
   latency, not safety.
3. The leader computes the range's order root from the bytes it placed, extends the anchor chain and proposes the
   range. Followers recompute that root from their own copy of the bytes before they vote (`consensus.md`).

**Admission before a position.** A datagram that cannot be placed takes no position. When the open range has no
room the leader sends `"TC/api-busy/v1"`: refusal code `u32` 18, the number of requests in the dropped datagram,
the dropped datagram's 32-byte message identity, and the range index `k` it waited for
(`core_b_external_api_source.cuh` `transmit_busy`). The message is unsigned. It proves nothing. A client should
resend.

**Malformed input.** Datagrams that do not decode are counted and dropped without a reply. A request that frames
correctly but is invalid (bad signature, truncated body, wrong nonce) is placed, then refused at execution with a
reason code in its reply row. Followers do not check request signatures before voting. Every validator checks them
at execution.

**What a client learns about arrival order: nothing it can prove.** The leader may order the requests it receives
however it likes. Nothing it signs states when a request arrived or in what order. The position in a reply row is
the request's place in the agreed order, not evidence of arrival time. See "Arrival order evidence" below.

## Reply rows (production)

After a range commits, the leader sends compact replies, `"TC/api-result/v2"` (16 bytes), then
`k u32 | first u32 | count u32 | width u32 | a u32 field` (36-byte header), then `count` rows of 68 bytes
(`service.py` `chain_outcome`, `row_proofs.py` `row_head`):

| Offset | Bytes | Field |
|---|---|---|
| 0 | 32 | identity: `SHA-256` of the whole request as sent, signature included |
| 32 | 8 | position |
| 40 | 1 | admission |
| 41 | 1 | kind |
| 42 | 1 | status (0 applied) |
| 43 | 1 | reason |
| 44 | 4 | control |
| 48 | 4 | fills |
| 52 | 4 | filled |
| 56 | 4 | rested |
| 60 | 8 | notional |

At most 17 rows fit in one datagram.

**When the leader releases them.** Only after the range is covered by a COMMIT certificate the leader applied,
and after the range's result certificate formed with the leader's own result in it (`result_cert::reply_ready`).
With row proofs on, also only after the range's proofs are built. The leader sends the certificate, then the
proofs, then the reply rows.

**What a reply row proves: nothing by itself.** It is unsigned. The leader alone could invent it. A row counts
only together with the range's result certificate and, for an applied row, its row proof.

**Repair.** A client that misses reply frames asks the leader with `"TC/api-repair/v1"` (16 bytes) followed by
`k, first, mask, floor` (each `u32`; `service.py` `repair_probe`). The leader resends the range's certificate with any
repaired frame. The leader keeps repair state for a bounded number of recent ranges (`TC_TERM_API_REPAIR_SLOTS`).

## Result certificate (production)

`"TC/api-cert/v1"` (16 bytes), 200-byte head, then one row per signer (`result_cert::put_api_certificate`):

| Offset | Bytes | Field |
|---|---|---|
| 16 | 4 | `k` (range index in the term) |
| 20 | 4 | signer mask |
| 24 | 4 | `n`, the number of signers |
| 28 | 4 | market |
| 32 | 32 | chain id (the genesis id of the chain's first term) |
| 64 | 32 | this term's genesis id |
| 96 | 8 | position (the range's end) |
| 104 | 32 | node (the range's anchor id) |
| 136 | 32 | state root after the range |
| 168 | 32 | receipt root of the range |
| 200 | `68 · n` | per signer, ascending: signer `u32`, Ed25519 signature (64) |

Each signature is over the 204-byte statement

```
"amoeba/tensor/result-cert/v1" (32) || chain id (32) || term genesis id (32) || market u32
|| position u64 || node (32) || state root (32) || receipt root (32)
```

under the signer's hot key for this term.

**How to verify one** (`service.py` `certificate_keys`, `verify_certificate`):

1. Obtain the term's genesis description. Check each validator's hot-key grant: the grant must include the
   receipts purpose (bit 1) and carry a valid Falcon signature by that validator's root key over the grant
   statement. The grants must rebuild the term's genesis id (`consensus.md`, "Keys"). An all-zero grant means that
   validator sits the term out and has no key.
2. Check that the market, chain id and genesis id match, that the signers are distinct, ascending, consistent with
   the mask, and that their weights reach `q = W - floor((W - 1) / 3)` (3 of 4 with production weights 1, 1, 1, 1).
3. Rebuild the statement and verify every signature. One bad signature rejects the whole certificate.

**What it proves.** Validators of quorum weight signed that they executed the range whose anchor is `node`, and
that the result was this state root and receipt root. If Byzantine weight is below `q`, at least one honest
validator signed. An honest validator signs only a range its execution module ran after a verified COMMIT
certificate, and only if `node` is the anchor its ordering module holds for that range (`next_to_sign`). The
certificate therefore implies, under that assumption, that the range was committed and executed.

**What it does not prove.**

- It does not carry the COMMIT certificate. It names the anchor, not the ranges or their order roots. Linking
  `node` to specific request bytes needs the range data (the ranges and bodies), which the client does not get.
- It says nothing about requests that were refused (see row proofs), nor about requests that never got a position.
- It is valid only under the term's hot keys. Trusting those keys means trusting the genesis description. For a
  later term, that trust comes from the previous term's quorum-signed term-end statement (`consensus.md`, "Between
  terms"). A client that wants to verify from the chain's first term must follow that chain of statements.
- The signatures are Ed25519. They are not post-quantum evidence. The Falcon grant protects the binding of hot key
  to validator, not the certificate's signatures.
- A result certified after the newest background checkpoint can be lost if every validator loses memory at once
  and the operator re-anchors a new chain (`consensus.md`, "Restart and catch-up").

## Row proofs (production)

A row proof ties one applied reply row to the certified receipt root (`core_b_row_proofs.cuh`, `row_proofs.py`).
The production build sends them (`TC_ROW_PROOFS=1`), and the reference gateway counts an applied row only with a
valid proof.

**The receipt tree.** One leaf per *applied* request of the range, in position order. The tree has the RFC 6962
shape with interior nodes `SHA-256("amoeba/tensor/merkle-node/v2" || left || right)`. Its root is the receipt
root in the result certificate.

```
request id = SHA-256("amoeba/tensor/request/v1" || request header and body (104 + body length bytes))
outcome    = position u64 || status u8 || reason u8 || 0 u16 || fills u32 || filled u32
             || rested u32 || notional u64                                     (32 bytes)
event      = SHA-256("amoeba/tensor/event-leaf/b1" || request id || fills (24 bytes each) || outcome)
leaf       = SHA-256("amoeba/tensor/receipt-leaf/b1" || event || arrival u64 || ring slot u32)
```

A fill record is `maker position u64 || maker account u32 || price u32 || qty u32 || 0 u32`. The outcome fields are
taken from the reply row, so a changed row no longer hashes to its leaf. Builds with the credit line
(`TC_CREDIT=1`) use their own event-leaf function (`proof_event_leaf`); this document does not cover its layout.

**Worm VM v2 rows** (kinds 19 to 23, in the VM-on builds; [worm.md](worm.md)) bind the bank's manifest head after
the row in place of the request id, and a `WORM_TICK` at position P that placed n orders gives positions P + 1 to
P + n leaves of their own, with the tick's arrival and ring slot:

```
v2 request id = SHA-256("amoeba/tensor/worm-vm-leaf/v2" || request id || manifest head after the row)
placement j   = SHA-256("amoeba/tensor/event-leaf/b1" || SHA-256("amoeba/tensor/worm-vm-place/v2" || P u64 || j u32)
                || outcome (position P + j, status 2, filled 22, rested j, every other field 0))
```

A v2 row's outcome is a control outcome: status 2, `filled` = its kind, `rested` = its code (for a tick, n).

**Formats.**

- `"TC/api-proof/v1"` (one row, possibly in parts): `k u32 | row u32 | part u16 | parts u16 | leaf index u32 |
  leaves u32 | ring slot u32 | arrival u64 | fills u32 | fill_first u32 | fill_count u32 | depth u32` (64-byte
  head), then `fill_count` fill records, then `depth` 32-byte hashes of the audit path from leaf to root (part 0
  only). Used for a row too large for a batch.
- `"TC/api-proof/v2"` (batch, the default): `k u32 | leaves u32 | rows u16 | nodes u16 | 0 u32` (32-byte head),
  then per row `row u32 | leaf index u32 | ring slot u32 | fills u32 | arrival u64 | receipt leaf (32) | fill
  records`, then `nodes` 32-byte hashes of one multi-proof for all the rows, taken level by level from the leaves
  up. A batch holds one client's rows from a window of 256 consecutive rows, at most 64 rows. Each datagram stands
  alone.
- `"TC/api-proof/v3"` (Worm VM v2 rows): the `v2` batch with 48 more bytes after each entry's receipt leaf:
  `manifest head (32) | number u64 | time u64`. The manifest head is the one the row's leaf bound. Number and time
  are a `WORM_TICK`'s nonce and leader-stamped time, from which its client rebuilds the tick row
  (`row_proofs.py: leader_row_request`), and 0 for every other row. A client's v2 rows come in their own batches.

**How to verify.** Recompute the leaf from your own signed request, the reply row as received and the proof
entry's fills, arrival and slot (for a v2 row, the request id bound with the entry's manifest head). Check that it
equals the entry's leaf. Rebuild the root from the leaves and the path or multi-proof, and compare it with the
receipt root of a result certificate you verified.

**What it proves.** Given a valid result certificate for the range: this exact request (by its signed bytes) was
applied at this position, with these fills and this outcome, in the execution a quorum certified.

**What it does not prove.**

- **Refusals.** A refused request has no leaf and no proof. A refused row is only as trustworthy as the leader.
- **Absence.** It cannot show that a request is *not* in a range, or was not applied twice. Duplicate
  execution is prevented by the nonce rules at execution, not by the proof.
- **Arrival.** In production the arrival number and ring slot are always 0 (below).
- **Counterparties.** A fill record names the maker's position and account, but proves nothing about the maker's
  request beyond what the leaf hashes.

## Arrival order evidence

**Production: absent.** The receipt leaf has fields for an arrival number and a ring slot, but nothing on the
production path fills them. The execution job reads them with `arrival_get` (`core_b_exec.cuh`), which returns
`(0, 0)` when no note was written, and no production code calls `arrival_put`. Proofs recorded from the production
build carry `arrival = 0, slot = 0`. A client cannot show that the leader took a later request ahead of its own.

**Built, not in production: the arrival log** (`arrival.cuh`, HotStuff actor path). Each validator keeps a hash
tree of the requests it took in, in order:

```
leaf(k) = H("amoeba/tensor/arrival-leaf/v1" || slot_k || request_k)
root(n) = H("amoeba/tensor/arrival-log/v1" || genesis || market || signer || n || tree(leaf(0..n)))
```

A request's receipt leaf carries its arrival number and ring slot. The leader's signed receipt head carries the
log's size, its root and the previously signed root. From a run of one leader's signed heads, a client or follower
could show:

- that the leader acknowledged a request at a given number and slot;
- that it executed a later arrival ahead of an earlier one that could already run (`arrival_passed`,
  `arrival_needed`);
- that it gave one number to two requests.

It could not show:

- anything about a request the leader never acknowledged, or reordering before the first signed head that
  covers it;
- anything across a restart or a change of leader;
- anything upstream of the receive ring.

Followers would count findings. Nothing would act on them. Since these heads would be Ed25519 signatures, the
evidence would not be post-quantum.

## Tentative and window receipts

**Production: none.** A client receives nothing about its request before the range commits and its result is
certified. There is no early result.

**Built, not in production.** In the HotStuff actor path (`receipts.cuh`, `client.cuh`), the leader executes
ahead of agreement and signs one *step head* per window of executed requests with its hot key (receipts purpose),
under `"amoeba/tensor/early-receipt/b1"`:

```
domain (32) || genesis (32) || market u32 || leader u32 || view u64 || first u64 || count u64
|| step tree root (32) || arrival log size u64 || arrival log root (32) || previously signed head (32)
```

Each sender would get the head, the one signature, its own receipt leaf and the leaf's path in the step tree. Such
a receipt would prove only what that leader executed tentatively. It would be replaced by a certificate and could
be rolled back on another branch. It is not built into the production pipeline, which signs no per-request or
per-window receipt at all.

**Built, not in production: rolling receipts.** A separate fixture build (`TC_CB_TERM_LIVE_RECEIPTS`, the
`receipt-stream` fixture; domain `"amoeba/tensor/rolling-receipt/v1"`, 160-byte messages) streams committed receipts
with validator witnesses. The production build is the `live-stream` fixture without it.

## Client delivery

**Production.** Submission is plain UDP. There is no intake acknowledgement and no authenticated transport session.
The source address check assumes a trusted path and does not authenticate an on-path peer. A client learns that
its request was placed only from its reply after commit, or that it was not placed from a busy refusal. Resending
is safe against double execution: an identical signed request is refused at execution by its nonce, not executed
twice. For reference, the gateway in `service.py` resends a request that has no reply after 1 s, up to 3 times,
and resends after a busy refusal sooner. These are client policies, not protocol rules.

**Built, not in production.**

- Ordered TCP for the bootstrap grants (`TC_TERM_BOOTSTRAP_TCP`), or for all submissions
  (`TC_TERM_RELIABLE_INGRESS`). Frames carry a two-byte length prefix and use the same card admission path. Neither
  is set in the production profile.
- Retained delivery of refusals made before a position was assigned (`TC/api-deny/v2`, with a delivery generation
  that the client acknowledges). The service runs with edge admission off and `TC_TERM_EDGE_RELIABLE_DENIAL=0`.

**Designed (model only): an intake acknowledgement window.** A negotiated delivery lane would carry an
authenticated connection key and incarnation. Each original submission would get a delivery sequence and the
digest of its signed bytes. The GPU would retain verified frames in a bounded window and hand the contiguous
prefix to the arrival cursor. Only then would it advance a cumulative acknowledgement, with selective
acknowledgements for bytes held past a gap. A repeated packet would get the current acknowledgement, not a new
position. A deliberate resubmission of identical bytes would be a new submission. Restarts and leader handoff would
need durable or replicated delivery bindings, which are not designed. An executable model exists
(`delivery_window_model.py`). The wire format, key negotiation and card scheduling are not implemented.

## Checking a reply, end to end

For one applied request, with production builds:

1. Get the term's genesis description and check the hot-key grants against the validators' Falcon keys. For a
   term after the first, check the chain of term-end statements back to a genesis you trust (`consensus.md`).
2. Receive the result certificate for range `k` and verify it (above).
3. Receive the reply row and its row proof. Recompute the leaf from your signed request and the row as received.
   Rebuild the receipt root and compare it with the certificate's.
4. Treat the row as final. Know the limits: refusals are unproven, arrival order is unproven, and a whole-machine
   loss can, by an explicit operator action, re-anchor the chain before your range.
