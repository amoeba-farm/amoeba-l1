# Transactions and wire formats

This document describes what a client sends to an Amoeba L1 market, how it reaches the leader, what the leader
answers, and the HTTP API that sits in front of it. Keys, signature schemes and account opening are described in
[keys-and-identity.md](keys-and-identity.md). Market rules are in [markets.md](markets.md). Commitments, certificates
and proofs are in [state-commitments.md](state-commitments.md). How a client checks a reply end to end is in
[receipts.md](receipts.md).

The source of truth is the production code. Symbol names below are given with the file that defines them, for
example `auth_wire.cuh: parse`.

## Status

| Part | Status |
|---|---|
| Signed request envelope (104-byte header, body, signature) | Implemented, production |
| 64-byte transaction row (`TxVector`) | Implemented, production |
| UDP client datagrams to the leader (`TC/api-order/v1`, `TC/api-batch/v1`, `TC/api-pack/v1`) | Implemented, production |
| Reply rows (`TC/api-result/v2`), BUSY replies, repair probes | Implemented, production |
| Result certificates (`TC/api-cert/v1`) and row proofs (`TC/api-proof/v1`, `/v2`) | Implemented, production (see [state-commitments.md](state-commitments.md)) |
| Worm VM v2 request kinds 19 to 23, admission code 22 and row proofs `TC/api-proof/v3` | Implemented, production in the VM-on profiles (`TC_WORM_VM=1`; see [worm.md](worm.md)) |
| Shared-USDC transfers: `CASH` op 12 `OP_TRANSFER_OUT` and the transfer credit (kind 13 under its own domain) | Implemented, production in the transfer builds (`TC_MARKET_TRANSFER=1`), futures markets only |
| Spot market requests: a `CASH` request naming its asset, kind 23 as an AMBA deposit | Implemented, production in the spot market's build (`TC_SPOT=1`) |
| Arrival ordering into ranges, range bodies, order roots | Implemented, production |
| HTTP `/v1` API (gateway) | Implemented, production; it is a relay and a read view, not a trust root |
| TCP bootstrap channel for clients | Implemented, not enabled by the production profiles |
| Edge signature admission and its denial messages (`TC/api-deny/v1`, `/v2`) | Compiled in, switched off at run time by the production profiles |
| Maker-slot request kinds 4 to 6 and placement kind 8 | Absent from production builds (`TC_MAKER_SLOTS` is off) |

## Conventions

- All integers are little-endian unless stated otherwise.
- `H` is SHA-256.
- `D(name)` is the ASCII string `name` followed by zero bytes up to 32 bytes. Where a domain is hashed without padding,
  this document says so.
- `||` is concatenation.
- A "position" is a market's 1-based execution position (`MarketState.executed`). An "arrival position" is the
  leader's count of ordered requests. The two differ because a refused request takes an arrival position but no
  execution position (see [Admission](#admission-and-outcome)).

## The signed request

Every request to a market, signed or not, has the same envelope (`auth_wire.cuh: begin, finish, parse`):

```text
request = header (104 bytes) || body (body_len bytes) || sig_len (u16) || signature (sig_len bytes)
```

The bounds are `MAX_BODY_BYTES` 64 for the common kinds, `MAX_SIGNATURE_BYTES` 713 (the largest Falcon-512 `det512`
compressed signature) and `MAX_REQUEST_BYTES` = 104 + 64 + 2 + 713 = 883 bytes. Every kind fits that bound, including
the larger `KEY`, `SLH_PART` and `WORM_UPLOAD_PART` bodies (`auth_wire.cuh` static asserts).

### Header

| Offset | Size | Field | Rule |
|---:|---:|---|---|
| 0 | 32 | domain | `D("amoeba/tensor/auth/v1")` |
| 32 | 32 | chain id | The chain id the request signs (see below) |
| 64 | 4 | kind | See [Request kinds](#request-kinds) |
| 68 | 4 | market | The market id |
| 72 | 4 | account | The account slot |
| 76 | 4 | reserved / R commitment, part 1 | Zero, except for a paired root's root-signed request |
| 80 | 8 | nonce | See [Nonces](#nonces-as-they-shape-the-format) |
| 88 | 8 | session | Session id, or a part index for `KEY` and `SLH_PART`, or the object for `WORM_UPLOAD_PART` |
| 96 | 4 | body_len | Must equal `body_size_of(kind, session)` |
| 100 | 4 | reserved / R commitment, part 2 | Zero, except for a paired root's root-signed request |

The chain id field holds term 1's genesis id for the market's chain (`auth_wire.cuh: signing_chain`). Every later
term carries the same value, so a session granted once keeps signing across terms. The gateway publishes it as
`l1.markets[].chainId` in `GET /v1/config`. A request with another value is refused `WRONG_GENESIS`.

Bytes 76..79 and 100..103 carry the first 8 bytes of `H("amoeba-l1/slh-r/v1" || R)`, where the 18-byte domain is
hashed without padding and `R` is the first 16 bytes of the request's SLH-DSA backup signature. Only root-signed kinds
of an account whose root has an SLH-DSA half may set them (`auth_wire.cuh: r_commit_kind, r_committed`). Every other
request keeps them zero. The details belong to [keys-and-identity.md](keys-and-identity.md).

### What is signed, and the two request hashes

- **Signed bytes.** The signature covers exactly `header || body`: `104 + body_len` bytes. It does not cover the
  length prefix or the signature (`auth_wire.cuh: parse`, `signed_len`; `auth.cuh: apply_with`).
- **Request id.** `H(D("amoeba/tensor/request/v1") || header || body)`. This is what the chain commits in the
  request's event leaf and what retry detection compares (`auth.cuh: apply_with`).
- **Identity.** `H(request)`: plain SHA-256 of the whole request, signature included. Reply rows, BUSY replies and
  repair probes name a request by this value (`core_b_external_api.cuh: capture`; `service.py: submission`).

### Request kinds

| Kind | Name | Body bytes | Signed by | Notes |
|---:|---|---:|---|---|
| 1 | `GRANT` | 32 (Ed25519 public key) | Account root | `session` must equal `nonce` |
| 2 | `REVOKE` | 0 | Account root | |
| 3 | `TRADE` | 64 (a transaction row) | Session key | Ed25519 (exactly 64-byte signature) or Falcon-512 session |
| 7 | import | 64 (a transaction row) | Nobody | Oracle and credit rows; 170 bytes total, signature length 0; accepted only when each validator's own checked-value ring holds the same row, except `OP_HOUSE_REVENUE`, whose amount the card computes from its own state ([markets.md](markets.md#settlement), [oracle.md](oracle.md)) |
| 9 | `CASH` | 64 (a transaction row) | Account root | Deposit, withdraw, oracle-in; in transfer builds the transfer debit `OP_TRANSFER_OUT` ([Shared-USDC transfers](#shared-usdc-transfers)); on the spot market `side` names the asset |
| 10 | `OPEN` | 32 (`H(Falcon key)`) | The key being opened | `session` 0, `nonce` 0; only into a slot an opening deposit funded for that key |
| 11 | `KEY` | 481 | Nobody | One half of a Falcon-512 public key; `session` 0, `nonce` = part index 0 or 1 |
| 12 | bridge deposit | 64 | Validator quorum | Signature field holds 3 to 8 validator attestations of 73 bytes ([bridge.md](bridge.md)); an opening deposit names a key in body bytes 8..40 |
| 13 | `WORM` | variable | A validator hot key | House-maker quote section ([worm.md](worm.md)) |
| 13 | transfer credit | 64 | Validator quorum | Transfer builds only. The header's domain is `D("amoeba/xfer/request/v1")` in place of the auth domain, which tells it from a `WORM`; 365 or 430 bytes, 3 or 4 signatures of 65 bytes ([Shared-USDC transfers](#shared-usdc-transfers)) |
| 14 | `WORM_PLACE` | 16 | Nobody | Placed by the leader after a `WORM` |
| 15 | `GRANT_KEYED` | 64 | Account root | Scheme byte, 31 zero bytes, key or key hash |
| 16 | `SLH_PART` | 32 + piece | Nobody | A piece of an SLH-DSA backup signature |
| 17 | `ROOT_CHANGE` | 64 | Account root | |
| 18 | `OPEN_PAIR` | 64 | The key being opened | Funded as `OPEN` |
| 19 | `WORM_UPLOAD_PART` | 768 | Nobody | One part of a Worm VM v2 image or of replacement weights: the next part's request id (zero at the end), then 736 payload bytes. `session` = object type (high 32 bits) and total length (low 32 bits), `nonce` = part index; 874 bytes total, signature length 0 |
| 20 | `WORM_REGISTER` | 64 | Account root | `session` 0; the image's first part id (32), the sub-account (u32), 28 zero bytes |
| 21 | `WORM_CONTROL` | 64 | Account root, or a session for `PAUSE` | Byte 0 the operation (0 to 8), byte 1 the authority (1 root with `session` 0; 0 a session), bytes 2..7 zero, bytes 8..15 the worm id (0 for operations 5 to 7), the argument from byte 16 ([worm.md](worm.md)) |
| 22 | `WORM_TICK` | 64 | Nobody | Placed by the leader as a range's last row: account 0, `session` 0, `nonce` the tick number, body the leader-stamped time (u64, milliseconds) then zeros. One a client sends is dropped |
| 23 | `WORM_FUND` | 64 | Validator quorum | Kind 12's form for bridged AMBA: total (u64) and 56 zero bytes, then 3 to 8 attestations of 73 bytes over AMBA figures ([bridge.md](bridge.md)) |

Kinds 19 to 23 exist in builds with `TC_WORM_VM=1` (the VM-on profiles), and kind 23 also in the spot market's build,
where it is an AMBA deposit ([bridge.md](bridge.md)): it executes as `OP_BRIDGE_IN` with `side` 1 and credits the
account's AMBA, and an opening one names a key in body bytes 8..40, as kind 12 does. Other builds refuse them
`MALFORMED`. On the AMBA spot section's worm builds ([worm.md](worm.md#68-on-the-amba-spot-market)) kinds 19 to
22 name the section as their market and kind 23 stays the AMBA deposit: there is no `WORM_FUND`, and the stake moves
by `CASH` ops 15 and 16.

Every kind except `TRADE`, and a `WORM_CONTROL` signed by a session, is a root kind for nonce purposes
(`auth.cuh: apply_with`). Kinds 7, 12, 13, 14 and 23 are dispatched before the common parser (`auth.cuh: apply_with`).
After the parse, a request whose account is a bound worm sub-account is refused ([worm.md](worm.md)); kinds 19 and
22 are then applied before any key or nonce rule, and kinds 20 and 21 after them. The key-related kinds (1, 2,
10, 11, 15 to 18) are specified in [keys-and-identity.md](keys-and-identity.md). This document covers their framing
only.

## The transaction row

`TRADE`, `CASH` and import bodies are one 64-byte row, `tc.cuh: TxVector`. The code describes it as a 16-lane row of
u32, so a run of transactions is an `[n, 16]` array.

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 1 | `version` | Must be 0 (`tc.cuh: VERSION`) |
| 1 | 1 | `op` | Operation (table below) |
| 2 | 1 | `side` | 0 bid, 1 ask; an import's source; on the spot market, a `CASH` request's asset (0 USDC, 1 AMBA) |
| 3 | 1 | `flags` | Must be 0 |
| 4 | 4 | `market` | Must equal the header's market |
| 8 | 4 | `account` | Must equal the header's account (an oracle payout's payee in an import) |
| 12 | 4 | `price` | Tick, 0..1023 |
| 16 | 4 | `qty` | Lots |
| 20 | 4 | `pad` | Must be 0 |
| 24 | 8 | `nonce` | Must equal the header's nonce |
| 32 | 8 | `target` | Cancel: the order's position. Import: the oracle position `n` |
| 40 | 8 | `reserved[0]` | Amount (cash ops, imports); zero for trades |
| 48 | 16 | `reserved[1..2]` | Withdraw destination commitment; zero otherwise |

Operations by request kind:

| Kind | `op` values |
|---|---|
| `TRADE` (3) | 1 `OP_LIMIT`, 2 `OP_CANCEL` |
| `CASH` (9) | 8 `OP_DEPOSIT`, 9 `OP_WITHDRAW`, 11 `OP_ORACLE_IN` (only in builds with oracle cash), 12 `OP_TRANSFER_OUT` (transfer builds; its own body layout, below), 15 `OP_WORM_STAKE` and 16 `OP_WORM_UNSTAKE` (the AMBA spot section's worm builds: `side` 1, the amount in `reserved[0]`; [worm.md](worm.md#68-on-the-amba-spot-market)) |
| import (7) | 3 `OP_CLOSE`, 4 `OP_SETTLE`, 5 `OP_ORACLE_PRICE`, 7 `OP_CREDIT` (credit builds), 8 `OP_ORACLE_OUT` (oracle-cash builds), 9 `OP_HOUSE_REVENUE` (credit and oracle-cash builds) |
| bridge deposit (12) | Executed internally as 10 `OP_BRIDGE_IN`; never accepted in a request body. On the spot market `side` is 0 (USDC) |
| transfer credit (13, transfer builds) | Executed internally as 13 `OP_TRANSFER_IN` |
| AMBA deposit (23, spot market) | Executed internally as 10 `OP_BRIDGE_IN` with `side` 1 (AMBA) |

Op numbers are scoped by request kind: `OP_DEPOSIT` (8) in a `CASH` body and `OP_ORACLE_OUT` (8) in an import body are
different operations.

`auth_wire.cuh: parse` refuses a `TRADE` or `CASH` body as `MALFORMED` (no position) when `version`, `flags` or `pad`
is not zero, when `market`, `account` or `nonce` differ from the header, when the op is not allowed for the kind, or
when a reserved word is set where the kind forbids it. A withdraw's `reserved[1..2]` hold the first 16 bytes of
`H("amoeba/withdraw-destination/v1" || destination)`, with the 30-byte domain hashed unpadded and a 32-byte
destination. A zero value means no destination. The chain keeps nothing else of the destination.

### Shared-USDC transfers

In transfer builds (`TC_MARKET_TRANSFER=1`) an account moves USDC from one futures market to another in two
requests: a debit on the source market, which the account signs, and a credit on the destination, which the
validators sign. The rules are in [markets.md](markets.md#usdc-between-markets). How the validators turn a debit into
the signatures of its credit is in [bridge.md](bridge.md).

**The debit** is a `CASH` request with `op` 12 (`OP_TRANSFER_OUT`), signed by the account's root (`session` 0). Its
body is not the transaction row: it names the destination (`auth_wire.cuh: parse`;
`bridge_validators.py: transfer_out_body`).

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | `version`, 0 |
| 1 | 1 | `op`, 12 |
| 2 | 2 | Zero |
| 4 | 4 | Destination market |
| 8 | 4 | Destination account |
| 12 | 4 | Zero |
| 16 | 32 | Destination chain id |
| 48 | 8 | Amount, in USDC base units |
| 56 | 8 | Open tag: 0, or the funding tag of the key that will open the destination slot (`auth.cuh: funding_tag`; its low three bits are 001) |

A body with a nonzero `session`, a nonzero byte 0, 2 or 3, nonzero bytes 12..15, or another open tag is `MALFORMED`.

**The credit** is a request of kind 13 whose header domain is `D("amoeba/xfer/request/v1")`
(`auth_wire.cuh: transfer_request`; `bridge_chain.cuh: transfer_refusal`). The header's chain id, market and account
are the destination's; its nonce, session and reserved words are zero, and `body_len` is 64. The body:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | Source market |
| 4 | 4 | Zero |
| 8 | 8 | Sequence number on the source's lane to this market (above 0) |
| 16 | 8 | Amount (above 0) |
| 24 | 32 | `H(fact)`, the hash of the source's 184-byte transfer fact |
| 56 | 8 | Open tag, as in the debit |

Then a `u16` signature length of 195 or 260 and 3 or 4 entries of 65 bytes: a signer index (increasing) and an
Ed25519 signature by that validator's hot key, over the 200-byte observation in [bridge.md](bridge.md). The whole
request is 365 or 430 bytes. Its request id is `H(D("amoeba/tensor/request/v1") || header || body)`. Admission refuses
it `WRONG_GENESIS` for another chain id; `WRONG_MARKET` when the destination is not this market, or the source is this
market or not in its registry; `UNKNOWN_ACCOUNT`; `BAD_SIGNATURE`; `ALREADY_EXECUTED` for a sequence number already
credited, and `NONCE_GAP` for one past the next. An opening credit (open tag set) goes to the named slot if that slot
is keyless and either already bound to the same key or bound to none and empty; otherwise to the next such slot
after it, wrapping, and it is refused `ACCOUNT_TAKEN` if there is none. It binds the slot it credits to that key,
as an opening deposit does.

### The fixed-width trade

A `TRADE` signed by an Ed25519 session has a fixed size: `104 + 64 + 2 + 64 = 234` bytes
(`core_b_external_api_source.cuh: TRADE_BYTES`). Stored with its 4-byte length prefix it is a 238-byte record
(`STRIDE`). The batch and compact datagram formats below carry only this fixed-width form. A Falcon-session trade
(up to 883 bytes) travels in `TC/api-order/v1` datagrams.

## Nonces as they shape the format

Nonces prevent replay. They do not order a session's own actions. The rules below come from `auth.cuh`
(`NonceWindow`, `window_state`, `window_use`, `Cursor`, `apply_with`).

- **Root nonces** (every root kind) are consecutive per account. The account's cursor holds `next`. A nonce below
  `next` is `ALREADY_EXECUTED`; one above is `NONCE_GAP`. Grants also require `session == nonce`, so a session id is
  the root nonce that granted it.
- **Session nonces** (`TRADE`) use a window of `NONCE_WINDOW = 64`. The session keeps `top` (highest used + 1) and a
  64-bit bitmap of the nonces below it. A nonce is accepted once if it is above the highest, or inside the window and
  unused. A nonce more than 64 below the highest, or `UINT64_MAX`, is `NONCE_EXPIRED`. A used one is
  `ALREADY_EXECUTED`. A skipped nonce never stalls a session.
- **`KEY` parts** use nonce 0 and 1 as the part index with session 0. `OPEN` and `OPEN_PAIR` use session 0 and nonce 0.
  `SLH_PART` uses the root request's nonce and the piece index as session.
- **Worm VM v2.** `WORM_REGISTER` and a root `WORM_CONTROL` use root nonces; a session's `WORM_CONTROL` (`PAUSE`) uses
  that session's window. In `WORM_UPLOAD_PART` and `WORM_TICK` the nonce field is the part index and the tick number,
  not a nonce. `WORM_FUND`, like kind 12, has none: its monotone total orders it.
- **Retries.** A validator keeps the most recent results in a ring of `H` entries (`TC_HISTORY`, 8,192 in production
  builds). A request whose account, key and nonce match a kept result is answered `RETRY` with the kept result if
  its request id matches, and `NONCE_CONFLICT` if it does not. Neither takes a position. The ring is not part of
  the state root.
- **Across terms**, root cursors and session nonce windows are carried into the next term's opening state, so a
  request cannot be replayed in a later term even though it signs the same chain id.

## Client to leader: datagrams

A client sends each request to the market's leader in one UDP datagram. In production builds the leader accepts
any client address (`TC_OPEN_CLIENTS=1`; `core_b_external_api_clients.cuh: api_sender`) and answers each request at
the address it came from. There is no session or connection setup.

### Frame

The UDP payload is a 106-byte frame header followed by at most 1,200 bytes of payload
(`fragments.cuh: encode_header, decode`; `service.py: frame`):

| Offset | Size | Content |
|---:|---:|---|
| 0 | 42 | A fixed Ethernet, IPv4 and UDP header image. The leader checks it: source id 6 (`external_api::ID`), destination id 1, EtherType 0x0800, protocol 17, ports 9100, lengths, IPv4 checksum |
| 42 | 16 | `"TC/fragment/v1"` zero padded |
| 58 | 32 | Fragment id (for API messages, the client's choice; the gateway uses the request's identity) |
| 90 | 4 | total payload bytes |
| 94 | 4 | fragment index (0 for API messages) |
| 98 | 4 | this fragment's payload bytes (must equal total for API messages) |
| 102 | 4 | reserved, zero |
| 106 | n | payload |

API messages are single-fragment: `index` 0 and `total == length` (`core_b_external_api_source.cuh: assemble`).

### Submission payloads

| Tag (16 bytes, zero padded) | Layout after the tag | Contents |
|---|---|---|
| `TC/api-order/v1` | `k u32, at u32, offset u32, length u32` (32-byte header) | One request of any kind, `length` bytes |
| `TC/api-batch/v1` | `k u32, at u32, offset u32` (28-byte header); `count = at >> 16` | `count` fixed-width 234-byte `TRADE` requests, at most 5 |
| `TC/api-pack/v1` | 28-byte header, then the term's genesis id (32) | `count` trades in a 114-byte compact projection, at most 10 |

In production the leader orders by arrival (`TC_TERM_ARRIVAL=1`), so it ignores `k`, the low half of `at` and
`offset`. They exist for a fixed-schedule mode used by tests. The gateway sends zeros.

The compact projection (`core_b_term_funded_pack_fixture.cuh: body_pack::position`) keeps only the bytes that vary
between fixed-width trades of one market and term: the header's account (4), nonce and session (16), the row's `op`
and `side` (2), `account`, `price` and `qty` (12), `nonce` and `target` (16), and the 64-byte signature. The leader
rebuilds the 234-byte request from the public layout before storing it. The rebuilt request is what is ordered,
hashed and verified. The leader requires the datagram's 32-byte field to equal the term's genesis id and writes the
term's genesis id into the rebuilt request's chain-id field (`core_b_external_api_receive.cuh: compact_extent`,
`body_pack::Layout::expected`). That equals the chain id only in a chain's first term, so in later terms a compact
trade would be refused `WRONG_GENESIS`. This is read from the code; the production gateway sends only
`TC/api-order/v1` and does not exercise it. Prefer `TC/api-order/v1` or `TC/api-batch/v1`, which carry the request
bytes as signed.

A datagram that does not parse is counted and dropped, with no reply. A request that parses as a datagram but fails
admission is ordered and answered with a refusal row.

### Replies

| Tag | Layout | Meaning |
|---|---|---|
| `TC/api-result/v2` | Header (32): tag, `k u32`, `first u32`, `count u32`, `width u32`; then `shift u32`; then `count` rows of 68 bytes (at most 17) | Committed results of range `k` |
| `TC/api-busy/v1` | 64 bytes: tag, `code u32` (18), `requests u32`, the dropped datagram's fragment id (32), `k u32`, zeros | The open range had no room; the datagram was dropped; send it again |
| `TC/api-cert/v1` | See [state-commitments.md](state-commitments.md#result-certificates) | The range's result certificate |
| `TC/api-proof/v1`, `TC/api-proof/v2` | See [state-commitments.md](state-commitments.md#row-proofs) | Each applied row's place under the certificate's receipt root |
| `TC/api-proof/v3` | `TC/api-proof/v2` with 48 more bytes after each entry's receipt leaf: the manifest head the row's leaf bound (32), and a `WORM_TICK`'s number and time (u64 each, zero for other rows) | The same, for Worm VM v2 rows ([worm.md](worm.md)) |

The production profile sets reply format 1 (`TC_TERM_REPLY_FORMAT=1`), which is `TC/api-result/v2`. A reply row
(`core_b_external_api_source.cuh: result_word`; `service.py: chain_outcome`):

| Offset | Size | Field |
|---:|---:|---|
| 0 | 32 | identity: `H(request)` |
| 32 | 8 | execution position (0 when refused) |
| 40 | 1 | admission code |
| 41 | 1 | request kind |
| 42 | 1 | outcome status |
| 43 | 1 | outcome reason |
| 44 | 4 | control result (grants, revocations, backup contexts) |
| 48 | 4 | fills |
| 52 | 4 | filled lots |
| 56 | 4 | rested lots (limit) or removed lots (cancel) |
| 60 | 8 | notional |

A refused row has every field after the identity and admission code zero, except that in VM-on builds a
`WORM_REFUSED` or `MALFORMED` row carries the Worm VM v2 refusal, `class << 8 | code`, in its control field (zero for
a request the v2 rules did not refuse). `width` is the range's request count:
the leader may close a range early, so a client learns its width from here. `shift` is the number of this term's
requests before the datagram's first row that were refused.

The leader sends a range's replies only after a quorum certificate exists for the range's result and its own
result is among the signers (`core_b_result_certificate.cuh: reply_ready`). It sends the certificate, and with row
proofs on (`TC_ROW_PROOFS=1` in production) the proofs, before the range's first reply datagram.

### Repair

A client that lost reply datagrams sends `TC/api-repair/v1` followed by `k u32, first u32, mask u32, floor u32`
(32 bytes). The fragment id must be the identity of a row of that range, or of the previous range, that the asker
holds. `mask` names up to 32 reply frames starting at `first`. In close mode, bits 10..23 of `first` name the held row
and bit 24 selects the previous range (`core_b_external_api_source.cuh: receive_repair`). With open clients the leader
refuses terminal tokens from clients.

### Retransmission

A request without any reply can be sent again unchanged. If the leader already placed a copy, the resend is
answered `RETRY` with the kept result, or refused on its nonce once that result has left the ring. Either way a
resend never executes twice. The gateway resends after one second, up to three times (`service.py:
RESEND_AFTER_S, RESENDS`). The client should send again at once on `TC/api-busy/v1`.

## Leader side: ranges and order roots

The leader places requests in arrival order into **ranges** (`core_b_external_api_receive.cuh: assemble_arrival`).
A range is a run of consecutive arrival positions. It closes when it is full or after a short wait. The production
profile sets `TC_TERM_RANGE_CLOSE_WAIT_US=2000` and `TC_TERM_RANGE_CLOSE_MIN_ROWS=1`. Range slots are reused as a
ring (`TC_TERM_RANGE_RING`), so a term has no fixed range count. Rules at placement:

- An import (kind 7) is placed only if this validator's ring authorizes it, and it ends its range.
- A worm section (kind 13) is placed by the worm path.
- In VM-on builds a range that closes with rows in it takes one `WORM_TICK` (kind 22) as its last row, when it still
  has room for the tick's worst-case placements ([worm.md](worm.md)).
- A request that would not fit the open range's bytes or slots is refused whole. It gets a BUSY reply if the
  refusal was for room.
- A batch datagram's trades are placed together, possibly across consecutive ranges.

**Range body.** A range's ordered requests are stored as a body (`batch_wire_store.cuh`, kind `BODY_KEPT` = 2):

```text
body = kind u32 (2) || count u32
       || count x offset u32         (byte offset of record i from the body's start)
       || count x original index u32 (i for a range the leader built)
       || count x record             (record = length u32 || request bytes)
```

**Order root.** Each record has a leaf `H(D("amoeba/tensor/request-body/f1") || length u32 || request)`
(`proposal_fragments.cuh: body_leaf`). The range's order root is the RFC 6962 tree over those leaves in order, with
interior nodes `H(D("amoeba/tensor/merkle-node/v2") || left || right)`
(`core_b_external_api_grid_receive.cuh`, `warp_root`; `proposal_fragments.cuh: hash_pair`).

**Range anchor.** Ranges form a chain (`core_b_term_prefix.cuh: term_range_name`):

```text
anchor_id = H(D("amoeba/tensor/term-range/v1") || term genesis id || market u32 || term u64
              || begin u64 || end u64 || parent anchor id || order root)
```

A range follows its parent when `begin` equals the parent's position and `parent` equals the parent's id. The
anchor's position is `end`. Validators vote on anchors. Each follower recomputes the order root from the body it
received, and a range whose recomputed root differs is not accepted (`core_b_term_funded_stream_fixture.cuh:
install_body`). Voting on anchors and body dissemination between validators are described in
[consensus.md](consensus.md).

The anchor id and its position appear in the range's result certificate as `node` and `position`.

## Admission and outcome

Each request in a range gets an admission code from `auth.cuh: Admission`. Only `APPLIED` takes an execution
position. A refused request leaves no trace in state or in the receipt root.

| Code | Name | Code | Name |
|---:|---|---:|---|
| 0 | `APPLIED` | 11 | `CAPACITY_UNAVAILABLE` |
| 1 | `RETRY` | 12 | `CORRUPT_STATE` |
| 2 | `MALFORMED` | 13 | `POSITION_EXHAUSTED` |
| 3 | `WRONG_GENESIS` | 14 | `ALREADY_EXECUTED` |
| 4 | `WRONG_MARKET` | 15 | `NONCE_EXPIRED` |
| 5 | `UNKNOWN_ACCOUNT` | 16 | `KEY_INCOMPLETE` |
| 6 | `BAD_SIGNATURE` | 17 | `ACCOUNT_TAKEN` |
| 7 | `UNKNOWN_SESSION` | 18 | BUSY (the leader's datagram code; never in a row) |
| 8 | `REVOKED_SESSION` | 19 | `SCHEME_REFUSED` |
| 9 | `NONCE_GAP` | 20 | `BACKUP_REFUSED` |
| 10 | `NONCE_CONFLICT` | 21 | `UNFUNDED` |

VM-on builds add 22 `WORM_REFUSED`: a Worm VM v2 rule refused the request. Like the other refusals it takes no
position and uses no nonce ([worm.md](worm.md)).

An applied request has an **outcome** `{status, reason, fills, filled, rested, notional}` (`tc.cuh: Outcome`).
Status 0 is accepted, 1 is rejected, and 2 is a control event (grants and similar, `auth.cuh: CONTROL_STATUS`).
House-worm events use statuses 4 to 8. An applied Worm VM v2 row (kinds 19 to 23) is a control event whose `filled`
is its kind and `rested` its code; for a `WORM_TICK`, `rested` is the number of orders it placed at the positions
after its own. A rejected outcome still takes its position and uses its nonce. For example, a
limit order refused for collateral is `APPLIED` with status 1 and reason 15. Outcome reasons are listed in
[markets.md](markets.md#validation-and-reasons).

Account slots: a request's `account` must be below the build's root count `R` (100,000 in the production profiles,
`runtime/genesis.cuh: ROOTS`), or it is `UNKNOWN_ACCOUNT`.

## The HTTP API (`/v1`)

The gateway (`service.py`) serves an HTTP API. It is not a validator and does not order, match or vote. In
production it holds no account keys: users sign in their own client and the gateway forwards the bytes. It also
replays every applied request with an independent book model (`traffic/oracle.py: Book`, and `SpotBook` for the
spot market) and reports a mismatch with the chain's outcome. Responses are JSON with `Cache-Control: no-store`. Errors are
`{"error": "..."}` with status 400, 404, 409, 500 or 503 (503 while the chain is between terms).

Order flow routes:

| Route | Request | Response |
|---|---|---|
| `POST /v1/l1/submit` | `{market, request: hex}`: a complete signed request (or a `KEY` part). Worm VM v2 requests (kinds 19 to 21) go this way; on the AMBA spot section's worm build also `CASH` 15 `STAKE` and 16 `UNSTAKE` of AMBA, which every other chain refuses 400 `no-worm-vm`, as it refuses a stake of USDC and a `FUNDS_OUT` there 400 `malformed` ([worm.md](worm.md#68-on-the-amba-spot-market)) | 200 `{status: "committed", account, market, admission, range, position, certificate, proof, outcome, identity}`; 409 `{status: "refused", ...}`; 202 `{status: "unanswered", ...}` |
| `GET /v1/l1/free-account?market=&root=` | `root`: hex `H(Falcon public key)` | `{market, account, index, opened}`: a hint for an `OPEN`; the chain decides. With `root`: the slot already funded for that key, else the one its `KEY` parts wait in, else a free one |
| `GET /v1/l1/account-nonces?market=&account=` | | `{market, account, opened, root, slh, position, rootNext, sessions: [{session, public, revoked, next}]}` |
| `GET /v1/config` | | Includes `l1.markets[]` with `id`, `marketId`, `symbol`, `product`, `quarter`, `label`, `chainId`, `expiryTs`, `oracle` (the spot market adds `kind: "spot"`, `base`, `quote`), `l1.relay`, and with shared USDC active `l1.bridge.sharedUsdc` `{version, group, groupId, homeMarket}` |
| `GET /v1/l1/status` | | Per market: term, genesis id, committed position, ranges, BUSY refusals, cross-check counts |
| `POST /v1/l1/usdc/{balance,quote-order,transfers}`, `GET /v1/l1/usdc/{terms,proof,transfers}/{chain}/{id}` | | Shared USDC (transfer builds): an account's USDC across the registry's markets (`balance`), the free USDC an order would need and the shortfall (`quote-order`), a signed `OP_TRANSFER_OUT` for the gateway to relay to its credit (`transfers`: 200 credited, 409 refused, 202 in flight), and the term, proof and transfer records behind them. The `POST` routes answer 503 until the registry is active |

In a `submit` response, `certificate` holds `{range, position, signers, stateRoot, receiptRoot}` from a certificate
the gateway verified. `proof` holds `{leaf, leaves, fills, arrival, slot}` from a row proof the gateway verified.
The audit path itself is not returned, so an HTTP client that wants to verify independently must talk to the leader
over UDP (as `l1_client.py` does). `outcome` is the gateway's replay of the request, which is cross-checked against
the chain's row.

A quarter's market listed ahead of its quarter ([markets.md](markets.md#quarter-markets)) takes no limit order
through the gateway until the quarter starts: `submit` (and, on test chains, the gateway's own order route) answers
409 `{error, tradingOpensAt}` (`service_api.py: not_trading`). Cancels and cash requests pass.

Read routes use the shapes of the earlier Solana site so the same front end reads both:

| Route | Response, in short |
|---|---|
| `GET /v1/markets` | `{markets: [market view]}` |
| `GET /v1/markets/{m}` | Market view: symbol, `product`, `productId` (one id for every quarter of a product), `quarter`, `label` (for example `RAMX Q1 27`), expiry, phase, `tradable` and `tradingOpensAt` (set while a quarter's market waits for its quarter), grid 1023, `k`, step value, index, settlement value and source, trade counts and volumes; on a VM-on market `wormVm`, the Worm VM v2 bank as the gateway's own replies show it (on the AMBA spot section's worm build also its `section` and `heldAmba`, each owner's AMBA its row holds for the bank). The spot market's view has `kind: "spot"`, `base` AMBA and `quote` USDC, its grid, prices in USDC per AMBA and amounts in AMBA, the 24-hour change, the book's liquidity, both assets' totals, and `droppedAtRoll` |
| `GET /v1/markets/{m}/book` | Resting orders with position, owner, side, lots, price |
| `GET /v1/markets/{m}/depth?lo=&hi=` | Aggregated bid and ask levels with cumulative lots |
| `GET /v1/markets/{m}/trades?limit=&before=` | Fills, newest first: taker, maker, lots, price, positions |
| `GET /v1/markets/{m}/candles?resolution=&from=&to=` | Candles; resolution 60, 300, 900, 3600, 14400 or 86400 |
| `GET /v1/accounts/{owner}` | Account view; `owner` is `l1-account-{n}`. On the spot market: both assets, held, free, received and sent, and the account's orders |
| `GET /v1/stream?market=` | Server-sent events: `book` on change, `trade` per new fill |
| `GET /v1/l1/oracle`, `GET/POST /v1/l1/oracle/calls`, `POST /v1/l1/oracle/encode` | Oracle definitions and user calls |
| `GET /v1/l1/bridge`, `/v1/l1/bridge/{account}`, `/v1/l1/backing` | Bridge configuration and balances (when a bridge is configured) |
| `POST /v1/l1/bridge/{transfer,withdraw,release,deposit-transaction,submit}` | Bridge moves; each carries the account's own signed `CASH` request. `deposit-transaction` with `root` (hex `H(Falcon key)`) prepares an opening deposit for a keyless slot whose two `KEY` parts for that key are pending. On a VM-on market, `asset: AMBA` moves worm stake: `deposit-transaction` prepares an AMBA deposit to the account's recipient, and `withdraw` carries the owner's signed `FUNDS_OUT` instead of a `CASH` request ([worm.md](worm.md)). On the spot market, `asset: AMBA` prepares a deposit to the account's AMBA balance (with `root`, an opening one). `release` takes its asset from the withdraw request (on the spot market its `side`); an `asset` that names the other is refused 400 `wrong-asset`. In validators mode `transfer` is refused: USDC moves between markets by shared-USDC transfers |
| `GET /v1/stake`, `/v1/accounts/{owner}/stake`, `POST /v1/stake` | The staking pool behind credit (credit builds only) |

A market is named by its key (`l1-{id}`), its symbol, its label, `"{symbol} L1"` or its numeric id; a product alone
(`RAMX`) names only the market whose symbol it is. Production runs markets 1 `RAMX`, 2 `NANDX` (2026-Q4 contracts),
3 `RAMX-27Q1`, 4 `NANDX-27Q1` (2027-Q1 contracts) and 5 `AMBA`, the spot market
([markets.md](markets.md#quarter-markets)). `start.sh` assigns ids 1, 2 and 3 to RAMX, NANDX and BATX only as its
default; any other market is given as `SYMBOL=ID:...`. Prices on the futures read routes are converted to index
values with the market's terms, and on the spot market to USDC per AMBA with its grid. The chain itself only sees
ticks 0..1023.

Routes where the gateway signs for an account (`POST /v1/l1/account`, `/v1/l1/orders`, `/v1/l1/cancel`) exist for
test chains only. They return 404 under `--no-legacy-signing`, which production uses. Operator routes
(`/v1/l1/admin/...`) are served only on a separate local admin socket.

## What is not in production

- **Maker slots.** Kinds 4 to 6 (`SLOT_ACTIVATE`, `SLOT_GUARD`, `SLOT_DISABLE`) and placement kind 8 exist in the
  source behind `TC_MAKER_SLOTS`, which production builds leave off. The house maker uses the worm kinds 13 and 14
  instead, and other owners' worms the Worm VM v2 kinds 19 to 23.
- **A test faucet.** `OP_DEPOSIT` in a `CASH` body credits only in builds with `TC_TEST_FAUCET=1` and a genesis that
  enables it. Production builds compile it out, so such a deposit is applied with reason `UNKNOWN_OP`. Collateral
  enters through kind 12 bridge deposits and, between futures markets of one registry, shared-USDC credits; the spot
  market's AMBA enters through kind 23.
- **Shared-USDC transfers on the spot market.** The spot market's build refuses `TC_MARKET_TRANSFER`, so `OP_TRANSFER_OUT`
  and the transfer credit do not exist there.
- **Per-request order fields beyond limit and cancel.** There is no market order, time-in-force, post-only flag,
  reduce-only flag or price range in the row. `flags` must be zero.
- **TCP for clients.** An ordered TCP bootstrap channel exists (`TC_TERM_BOOTSTRAP_TCP`) but the production profiles
  do not enable it. Clients use UDP.
