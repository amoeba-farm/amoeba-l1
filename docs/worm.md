# The worm: maker slots

A **worm** is a market-making model that runs on the validators' GPUs, next to the order book, so it can quote
without a network hop. The maker slot is its place on the chain: an owner account, the model, and the limits its
quotes must respect.

There are two designs, and they differ in what consensus checks. Both run in production: the VM-on builds run them
side by side in the same markets.

| | House worm (guarded model) | Worm VM v2 |
|---|---|---|
| What runs the model | A model runtime outside consensus, on one validator | An integer virtual machine that every validator runs identically, inside execution |
| Arithmetic | Floating point allowed (fp16 tensor-core matrix products) | Integers only, exactly specified |
| What validators agree on | The quotes the model output, checked against an exact **guard** | The VM's execution, its state and its orders |
| Who can run a worm | Slot 0 only, the house worm, set by configuration | Any account that stakes AMBA bridged from Solana and registers a worm image |
| Build switches | `TC_WORM_VIEW=1`, `TC_WORM_GUARD=1` | `TC_WORM_VM=1` |

This document covers the house worm (sections 1 to 5), the Worm VM v2 (section 6), and what is not built
(section 7). Market rules are in [markets.md](markets.md); request formats in [transactions.md](transactions.md).

## 1. What is in production

The production profiles build with `TC_WORM_VIEW=1` and `TC_WORM_GUARD=1` and require the house worm
(`service.house_worm: true`). The VM-on profiles (`production-credit-vm.json`, `production-credit-vm-transfer.json`)
keep both switches and the house worm and add `TC_WORM_VM=1`, so the house worm quotes beside the Worm VM v2's worms
(section 6). The AMBA/USDC spot market's build compiles neither the guard nor the VM ([markets.md](markets.md)).
One guard slot is used:

| Field | Production value |
|---|---|
| Slot | 0 |
| Owner | The house account, given to the service as `--house-worm ACCOUNT` (in the credit profile, the credit line's owner) |
| Home validator | 1 (a follower) |
| Model | `house0.model`, written by `worm.py house0`. Its id is the SHA-256 of the file; the chain records its first 8 bytes |
| Runtime | `libworm.so`, built from `worm.cu` with `-DWORM_LIB` |
| Guard | `levels_max 8`, `band 64` ticks, `max_size 1000` lots, `position_limit 500` lots, `max_age 1,000,000` positions |

The guard values are the defaults of class `Guard` in `house_worm.py`, which the service passes for slot 0.

## 2. The model side (off consensus)

### 2.1 Where it runs

`worm_host.py` loads `libworm.so` into a validator process's own CUDA context when `TC_TERM_WORM=1`. Worms never
run on the term's leader: `TC_TERM_WORM_ROLES` defaults to `1,2,3`. Each slot runs only on its home validator,
`home(s) = H[s mod |H|]`, where H is the set of followers (`TC_TERM_WORM_HOME=1`, the default). A worm launches
only while its validator's own execution stream has nothing queued (`TC_TERM_WORM_YIELD=1`): the chain's work
on that card goes first.

### 2.2 The view

The execution module has a read-only view kernel, `tc_live_sink_worm_view`, built under `TC_WORM_VIEW`. It runs
as one block on the model's own stream and reads the committed state in place between two reads of a sequence
word, `tc_worm_seq`. That word is odd while the committed state changes. The view keeps a read only if both
reads are equal and even, and gives up after 64 torn tries. It never writes chain memory and never waits for
the chain.

It writes one 632-byte `TC/worm-view/v2` record per slot (`core_b_worm_view.cuh`, struct `View`): the best bid
and ask, 16 levels a side (tick, lots, orders, the owner's own lots), the owner's position and collateral, and the
market's oracle mark (tick, its oracle position, the stream position it was applied at; `0xFFFFFFFF` when there is
none).

### 2.3 The model format `AMWORM01`

A model file is a 64-byte header (`FileHead`), a list of 48-byte op records (`FileOp`), and a weight blob. The
ops are:

| Op | Code | What it does |
|---|---|---|
| `linear` | 1 | Matrix product on tensor cores, fp16 inputs with fp32 accumulation, optional ReLU |
| `rmsnorm` | 2 | RMS normalization |
| `residual` | 3 | Add with clamp |
| `head` | 4 | The output head: quotes per level |

There are no loops, no branches and no memory between evaluations. The validator's runtime interprets the op
list, so no owner code runs. It checks shapes, tile multiples, and that every tensor lies inside the file. Every
slot in a bank has the same shape, with its own weights.

One evaluation is one CUDA graph: view, features, one launch per op across all slots, then the head and the
mailbox. It runs on a lowest-priority stream with at most one evaluation in flight. By default the next
evaluation starts after a new commit.

### 2.4 The mailbox

Each evaluation writes a 200-byte mailbox per slot: a sequence number (odd while being written), the model id,
the input position and time, a withdraw flag, the level count, 16 quotes (8 levels a side, each a price `u16` and
size `u32`), and a 32-byte output digest. The mailbox is in device memory, with a host-mapped mirror.

### 2.5 House worm #0

House worm #0 quotes a ladder of 8 levels a side around a reference price: the outside midpoint when the book is
two-sided, held to within one tick of the market's oracle mark when there is one (as the guard's reference,
section 4.2); otherwise the oracle mark; with neither, its anchor tick 512. Without a fresh mark the guard has no
reference and keeps nothing. Level l sits l + 1 ticks out with 10(l + 1) lots. It leans against
inventory: every 50 lots long moves each bid one tick further out and takes 2% off each bid's size per 10 lots;
at 500 lots long no bids are left. Short positions affect the asks the same way.

Its weights are written out exactly, not trained, so its quotes match a plain statement of the policy
(`house0_policy` in `worm.py`). `worm.py check` compares the GPU runtime's output with that reference: raw head
outputs within a tolerance, quantized quotes exactly, except quotes that round within the tolerance of a
half tick or half lot, which it counts separately.

## 3. From mailbox to chain

1. **Seal.** The home validator's ordering module reads its slots' mailboxes and seals each new output into a
   `WORM` event, signed with that validator's Ed25519 hot key, on the card. The section rides after the
   validator's vote datagram to the leader, as a trailing part that starts with the magic `0x314d5257` ("WRM1").
   The leader counts the vote first and only then reads the trailing part, so a section never delays or changes
   a vote. The ordering module also has a path that sends a section without a vote (`worm_seal::standalone`).
2. **Hold.** The leader keeps sections in an inbox (`worm_inbox.cuh`, 32 entries), dropping a section whose
   `seq` is not newer than the last one held for its slot.
3. **Place.** The leader puts held sections into the range it closes next: one `WORM` event, then one
   `WORM_PLACE` event per quote of that section. The leader can omit or delay a section. It cannot alter one,
   because the section is signed by the home validator.
4. **Apply.** Every validator applies both events exactly, in stream order (section 4).

### 3.1 Event formats

Both events use the ordinary request header (104 bytes, little-endian):

| Offset | Field | `WORM` | `WORM_PLACE` |
|---|---|---|---|
| 0 | domain, 32 bytes | `amoeba/tensor/auth/v1`, zero padded | same |
| 32 | genesis, 32 bytes | the **term's** genesis id | same |
| 64 | kind u32 | 13 | 14 |
| 68 | market u32 | the market | same |
| 72 | account u32 | the slot's owner | same |
| 76 | u32 | 0 | 0 |
| 80 | nonce u64 | the sender's `seq` | 0 |
| 88 | session u64 | the sender validator | 0 |
| 96 | body length u32 | | 16 |
| 100 | u32 | 0 | 0 |

Worm events carry the term's genesis id, not the chain id that user requests sign. The worm table starts empty
each term, so a section is bound to its term.

`WORM` body: `slot u16`, `flags u8` (bit 0 withdraw), `levels u8`, `model[8]`, `state_position u64`,
`state_id[8]`, `card_time u64`, `digest[32]`, then `2 x levels` quotes of `{price u16, size u32}`, bids then asks
by level. Then a `u16` signature length (64) and the sender's Ed25519 signature over the header and body.

`WORM_PLACE` body (16 bytes): `slot u16`, `index u8` (the section's quote index), `pad u8`, `seq u64` (the
`WORM`'s), `pad u32`. It carries no signature.

## 4. The guard (in consensus)

The worm table (`worm.cuh`, struct `Table`) is consensus state: 256 slots, the committee's hot keys, the oracle
mark, and a running digest that enters the state root.

### 4.1 Applying `WORM`

A validator applies a `WORM` event only if the signature verifies against the sender's hot key, the sender is
the slot's home, the `seq` is above the slot's last, and the model id is the slot's. It then runs the guard on
every quote, against the state at the event's position, and records a plan. If the kept set differs from what
rests, it cancels the slot's resting quotes.

### 4.2 The per-quote test

A quote is kept only if, in this order:

1. its level is below `levels_max`;
2. `0 <= price <= 1023` and `1 <= size <= max_size`;
3. the reference R exists and `|price - R| <= band`;
4. the owner's cumulative position stays within the limit: for bids `p + sum(sizes) <= position_limit`, for asks
   `p - sum(sizes) >= -position_limit`, where p is the owner's net lots;
5. it is post-only against the live book, and the owner can fund it. In a market with a credit line (the credit
   profile), a quote of the credit owner must also pass the carry rule described in [markets.md](markets.md).

**The reference R** (`worm.cuh: reference`) needs a fresh oracle mark: one applied at most `max_age` positions ago.
With no fresh mark R is absent and the slot withdraws, whatever the book holds. With one, R is the mark; when both
sides have an order that is not the slot owner's, R is the outside midpoint,
`floor((best outside bid + best outside ask) / 2)`, held to within `ANCHOR_TICKS` = 1 tick of the mark. Small
outside orders therefore cannot move the house worm's prices away from the mark.

**The oracle mark** is set by an oracle import with op 5 (`OP_ORACLE_PRICE`), checked against each validator's
import ring like other imports. An import whose oracle position is not above the mark's is refused with reason 17
(`MARK_NOT_NEWER`). See [oracle.md](oracle.md).

### 4.3 Applying `WORM_PLACE`

Each `WORM_PLACE` rests one kept quote of the pending plan as an **ordinary post-only order of the slot's
owner**. Its order id is its own stream position. Worm events may sit anywhere in a range; execution treats them
as barriers.

Result statuses in a worm event's reply: `PLACED` 4, `OMITTED` 5, `PLANNED` 6, `UNCHANGED` 7, `WITHDRAWN` 8.

### 4.4 Digests

Every slot record a worm event writes moves the table digest:
`digest = SHA-256(pad32("amoeba/tensor/worm-table/v1") || digest || slot u16 LE || slot record)`. Setting the
mark moves it with `pad32("amoeba/tensor/worm-mark/v1") || digest || mark record (24 bytes)`. A term with no mark
import keeps the digest it would have had without the mark.

## 5. Slot assignment

Slots are assigned by configuration, not by a request on the chain. At the start of each term every validator's
driver calls `tc_live_sink_worm_assign` with the same list (from `TC_TERM_WORM_SLOTS`, written by the service),
in the same order, after the execution module is initialized and before its first range. The call requires the
home to be a follower (not role 0). The owner's resting orders carried from the previous term become the slot's
resting quotes, so the slot's first `WORM` replaces them.

The service's replay applies the same events with an independent Python statement of the guard
(`worm_events.py`).

## 6. Worm VM v2

In the Worm VM v2 every validator runs each admitted worm once per market tick, with integer arithmetic only, so the
worm's execution, its state and its orders are consensus. It runs in production in the VM-on profiles. Any account
can run a worm: it stakes AMBA bridged from Solana (section 6.3), uploads an image, and registers it on a trading
sub-account allocated to it.

### 6.1 The machine

| Part | Summary |
|---|---|
| Tiers | Tier 1: code and weights up to 32,768 bytes, state 4,096, scratch 16,384, 65,536 units per invocation, compute weight 1. Tier 2: 262,144, 16,384, 49,152, 262,144 units, weight 4. Both: 8 intent slots |
| Upload image | `WormHeader` (152 bytes) `|| code || weights`. Code and weights hashes are SHA-256 of `amoeba/tensor/worm-code/v2` and `amoeba/tensor/worm-weights/v2` followed by the bytes |
| Machine | 16 64-bit registers; four memory regions (context read-only, weights read-only, persistent state, scratch) selected by address bits 31..30; loops through a hidden stack of depth 4 |
| Instructions | 8 bytes each; arithmetic, saturating and Q16 arithmetic, compares, loads and stores, forward jumps, bounded loops, `EMIT_ORDER`, `PRECOMPILE`, `HALT`. Every program is verified statically before it is registered |
| Precompiles | `MATMUL_I8`, `LUT_ACT` (ReLU, GELU, SiLU, sigmoid, tanh tables given as bytes), `SOFTMAX_Q`, `TREE_EVAL` |
| Meter | Each instruction has a fixed cost in units; running out faults. A fault rolls back the worm's state and discards its intents |
| Tick | Drawdown breakers; ranking by stake per compute weight; admission until the tick's unit capacity is used; intent validation with position and funding checks; one uniform-price batch auction per tick with a defined fill order |
| Commitment | A per-market subroot over all active worms' headers and states (`amoeba/tensor/worm-state/v2`, `amoeba/tensor/worm-root/v2`) |
| Vectors | Conformance vectors for instruction boundaries, precompiles, admission, rollback, the auction and the roots |

The CUDA code targets `sm_89`. The Rust crate is the reference it is compared with byte for byte (section 6.7).

### 6.2 On the chain

Five request kinds carry it (byte formats in [transactions.md](transactions.md#request-kinds)):

| Kind | Name | Sent by | What it does |
|---:|---|---|---|
| 19 | `WORM_UPLOAD_PART` | Unsigned; the header names the uploader | Stages one 736-byte part of a worm image (object 1) or of replacement weights (object 2). Each part names the next part's request id. Only an account with standing, worm-stake funds or a sub-account allocated to it, may stage |
| 20 | `WORM_REGISTER` | The owner's root | Registers the worm whose image starts at the named part, on the named sub-account |
| 21 | `WORM_CONTROL` | The owner's root, or one of its sessions for `PAUSE` | Worm and owner operations (section 6.4) |
| 22 | `WORM_TICK` | The leader | One tick of the market |
| 23 | `WORM_FUND` | A quorum of validators | Bridged AMBA into the owner's funds (section 6.3) |

**The bank.** Each market's consensus state holds one v2 bank (`coreb/bank.cuh: Bank`):

| Part | Contents |
|---|---|
| Stake rules | `min_slot_stake` (a Tier 1 worm's minimum; Tier 2 needs four times it), `notional_per_amba` (the most `max_position_notional` a whole staked AMBA allows), quote levels per side by stake (`levels_base`, `levels_step`, `levels_max`), `epoch_ms`, `fault_limit` |
| Funds | `funds[owner] = {available, unstaking, unlock_epoch}`: AMBA an owner can stake, and withdrawn stake waiting for its epoch to end |
| Allocations | `allocations[sub-account] = owner` |
| Registry | Up to 80 worms: header, owner, sub-account, cost basis, consecutive faults, the orders it owns, its persistent state |
| Bridged AMBA | `amba[owner] = {received, sent}`: the AMBA kind 23 ever credited and `FUNDS_OUT` ever sent back out |
| Market | The oracle mark (set by the same `OP_ORACLE_PRICE` imports as the guard's), the last tick with its time and epoch, the last eight batch trades |
| Staging | Upload parts waiting for a `WORM_REGISTER` or an `UPDATE_WEIGHTS`, at most 1,024 |

Code and weights bytes live in an append-only arena beside the bank, bound through the headers' hashes. Funds and
allocations hold up to 256 entries each.

**The opening.** At a market's first VM-on term every validator opens the same fresh bank from
`TC_TERM_WORM_VM_OPEN` = `funds;allocations;units;margin_bps[;params]`: initial funds and allocations, the market's
`max_tick_compute_units`, its initial margin in basis points, and the stake rules (`worm_vm_host.py: open_bank`,
`core_b_worm_vm.cuh: tc_live_sink_worm_vm_open`). Every later term carries the bank (section 6.6).

**Registration.** A `WORM_REGISTER` body is the id of the image's first part (32 bytes), the sub-account (u32) and
28 zero bytes. Before any change the chain checks (`bank.cuh: register_worm`): the sub-account is allocated to the
signer, has no worm registered on it and no resting order; the part chain is complete and all the signer's; the
image decodes and its bytecode passes the static verifier; the worm id is new; the header's owner is
`H("amoeba/tensor/worm-owner/v2" || chain id || market u32 || the signer's account u32)`; the declared stake meets
the tier's minimum, allows the header's `max_position_notional`, and is within the signer's available funds; the
header's peak equity equals the sub-account's marked equity; the registry has room. Applied, the stake moves from
the owner's funds into the worm, the parts are consumed, and the sub-account is bound to the worm.

**A bound sub-account is the VM's alone.** While a worm is registered on it, every request whose header names the
sub-account is refused (`WORM_REFUSED`, code 8), so no root or session can trade, cancel or withdraw on it
(`auth/apply_with.cuh`). It is funded with USDC before it is registered. `RETIRE` frees it (section 6.4).

**The tick.** When a range closes with rows in it, the leader adds one `WORM_TICK` row as its last row, if the
range still has room for the tick's worst case: `8 x min(floor(max_tick_compute_units / 65,536), 80)` placed orders
(`core_b_external_api_receive.cuh: worm_vm_place_group`). The row is unsigned, names account 0, and carries only its
number (the nonce) and the leader-stamped time in milliseconds. A `WORM_TICK` a client sends is dropped. On a
market with no other traffic the leader forces a range holding only a tick, at most once per
`TC_TERM_WORM_VM_IDLE_MS` (default 1,000), and only while its driver sees an active worm or withdrawn stake coming
due. These are the leader's choices; every effect is the validators' own.

Every validator applies the row at position P = executed + 1, with tick id P and, as its block hash, the event leaf
of the position before it (`worm_vm_auth.cuh: worm_vm_tick_opening`). The tick's time must not go back. A tick with
no active worm is refused (no position) unless withdrawn stake is due; then it only ends the epoch. Otherwise
(`coreb/tick.cuh`):

1. **Breakers.** An active worm whose equity has fallen more than `max_drawdown_bps` below its peak stops, and its
   orders leave. The others' peaks rise with their equity.
2. **Admission.** The rest are ranked by stake per tier weight, then worm id, and admitted while the market's
   `max_tick_compute_units` lasts: 65,536 units for a Tier 1 worm, 262,144 for Tier 2.
3. **Invocation.** Each admitted worm runs on a frozen snapshot of the book and its own funded view. On the
   execution walk's grid each runs as one 32-lane warp. `fault_limit` faults in a row stop a worm.
4. **Intents.** Each order intent is checked: a tick in 1 to 1022, the quote levels per side its stake allows, its
   position limit, and Core B's reserve rule over all of the sub-account's resting and staged orders, so every order
   a worm leaves is funded.
5. **Auction and placement.** One uniform-price batch auction clears the intents against the book, and fills settle
   on the accounts' funded rows. Every surviving fresh order then rests at the tail of its level as an ordinary Core B
   order, the j-th at position P + j. The event takes positions P to P + n; its reply row gives n in `rested`.
6. **Epoch.** Withdrawn stake whose epoch has ended becomes available (section 6.3).

### 6.3 Staking with bridged AMBA

A worm's stake is its owner's own AMBA, bridged from Solana ([bridge.md](bridge.md), section 7):

1. The owner deposits AMBA on Solana to its account's bridge recipient on that market's chain: the recipient USDC
   uses, on the AMBA mint.
2. Each validator reads the account's AMBA ledger and signs its **worm-stake figure**, `deposited - staked`. A
   carryover claim adds its staked part to both counters. That part counts in the house maker's credit pool, so it
   never also becomes worm stake.
3. A relayer joins three or more observations into a `WORM_FUND` (kind 23), in the form kind 12 has for a USDC
   deposit: the body is `total u64` and 56 zero bytes, followed by 3 to 8 validator attestations over
   `pad32("amoeba/bridge/deposit-amba/v1") || chain id || market u32 || account u32 || figure u64`. The chain checks
   it as it checks kind 12 (`worm_vm_fund.cuh: fund_refusal`): form, chain id, market, an account with a key, a
   quorum of granted hot keys over figures at or above `total`, and `total` above `amba[account].received`
   (`ALREADY_EXECUTED` otherwise). Applied, it takes one position, credits `total - received` to
   `funds[account].available`, and sets `amba[account].received = total`. A repeated certificate credits nothing.
4. The owner stakes from `available`: at `WORM_REGISTER`, or later with `STAKE_DELTA`.
5. To take AMBA back, the owner withdraws stake with `STAKE_DELTA`, waits for the epoch to end, and sends
   `FUNDS_OUT`. The validators then sign the release of that amount from the AMBA vault.

**The epoch rule.** A tick's epoch is its leader-stamped time divided by `epoch_ms`. Stake withdrawn during epoch e
waits in `unstaking`; the first tick of a later epoch makes it `available`. That tick runs even when no worm is
active.

### 6.4 `WORM_CONTROL`

The body (`wire.cuh: parse_control`): byte 0 the operation, byte 1 the authority (1: the account's root, session 0;
0: one of its sessions, `PAUSE` only), bytes 2..7 zero, bytes 8..15 the worm id, then the operation's argument and
zero padding. Operations 5 to 7 act for an account, not a worm, and name worm id 0.

| Op | Name | Signer | Argument | Effect |
|---:|---|---|---|---|
| 0 | `PAUSE` | The worm's owner, root or session | | The worm stops; its sub-account's resting orders are cancelled at this position |
| 1 | `RESUME` | The worm's owner | | Active again, if its stake meets the tier's minimum and allows its notional limit |
| 2 | `UPDATE_WEIGHTS` | The worm's owner | First part id of staged weights (32) | New weights for the same code, within the tier's image size |
| 3 | `UPDATE_LIMITS` | The worm's owner | `max_position_notional` u64, `max_drawdown_bps` u16 | New limits: drawdown at most 10,000 bps, notional within what the stake allows |
| 4 | `STAKE_DELTA` | The worm's owner | amount u64, direction u8 (0 add, 1 withdraw) | Add: `available` into the worm's stake. Withdraw: stake into `unstaking` until the epoch ends. A partial withdrawal must leave the tier's minimum and the notional limit covered; withdrawing all of it stops the worm and cancels its orders |
| 5 | `ALLOCATE` | The sub-account | owner u32 | `allocations[signer] = owner`; never to itself, never twice |
| 6 | `DEALLOCATE` | The sub-account | | Removes the signer's allocation; refused while a worm is registered on it |
| 7 | `FUNDS_OUT` | The owner | amount u64 (above 0), `after` u64, destination token account (32) | `available -= amount`, `amba[owner].sent = after`, where `after` must be the owner's `sent` plus `amount` |
| 8 | `RETIRE` | The worm's owner | | Removes a stopped worm (stake 0, inactive, no orders) from the registry. Its sub-account is free and signs again; the worm id can be registered again |

Every operation but `PAUSE` needs the root. `FUNDS_OUT` names its own `after`, so its release needs nothing but the
applied row, and an owner's withdrawals apply one at a time in the order they name. A worm is stopped once its whole
stake is withdrawn; its unstaking AMBA stays its owner's and becomes available with the epoch.

### 6.5 Refusals

A request the v2 rules refuse takes no position, uses no nonce and changes nothing. Its admission is
`WORM_REFUSED` (22), or `MALFORMED` for a body the v2 parse rejects, and its reply row carries `class << 8 | code` in
the control field: class 1 for a malformed body, 2 for a refusal. The refusal codes (`coreb/common.cuh`;
`coreb/bundle.rs: refusal_code`):

| Code | Refusal | Code | Refusal |
|---:|---|---:|---|
| 1 | `MALFORMED` | 15 | `BAD_LIMITS` |
| 2 | `WRONG_MARKET` (also kind 23 on a market whose bank was never opened) | 16-21 | `INCOMPLETE`: missing part, wrong index, wrong object, wrong length, wrong owner, bad link |
| 3 | `WRONG_CHAIN` | 24 | `REGISTRY_FULL` |
| 4 | `BAD_IMAGE` | 25 | `STAGING_FULL` |
| 5 | `DUPLICATE_WORM` | 26 | `SUB_ACCOUNT_BUSY` (resting orders at registration) |
| 6 | `WRONG_OWNER` | 27 | `STAKE_BELOW_MINIMUM` |
| 7 | `NOT_ALLOCATED` | 28 | `NOTIONAL_OVER_CAP` |
| 8 | `SUB_ACCOUNT_BOUND` | 29 | `OWNER_UNFUNDED` (an upload without standing) |
| 9 | `INSUFFICIENT_STAKE` | 30 | `ALREADY_ALLOCATED` |
| 10 | `STAKE_OVERFLOW` | 31 | `INSUFFICIENT_FUNDS` |
| 11 | `EQUITY_MISMATCH` | 32 | `WRONG_TOTAL` |
| 12 | `NO_MARK` | 33 | `SELF_ALLOCATION` |
| 13 | `UNKNOWN_WORM` | 34 | `NOT_STOPPED` |
| 14 | `OVER_BUDGET` | | |

A refused `WORM_TICK` uses the tick codes instead: 1 no active worm, 2 stale tick, 3 no mark, 4 invalid input
(for example a crossed book or a mark off the grid), 5 overflow of the node's working book. Kind 23's form, quorum
and total checks are ordinary admissions, as kind 12's.

### 6.6 Commitments, carrying and proofs

**Event leaves.** An applied v2 row's event leaf binds, in place of its request id, a hash of the request id and the
bank's manifest head after the row, with a control outcome (status 2, `filled` the kind, `rested` the row's code).
The manifest head hashes the bank's canonical serialization (`manifest.rs`) in 2,048-byte chunks. A tick's placement
j at position P + j has a leaf of its own (`coreb/leaf.cuh`):

```text
v2 request   = H(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || manifest head after the row)
chunk digest = H("amoeba/tensor/worm-manifest-chunk/v3" || chunk)
head         = H("amoeba/tensor/worm-manifest/v3" || chunk digests || manifest length u64)
placement j  = event_leaf(H(pad32("amoeba/tensor/worm-vm-place/v2") || P u64 || j u32), no fills,
                          head(P + j, status 2, filled 22, rested j))
```

Every change to the bank, a tick's included, is therefore under the range's receipt root.

**State root.** While a worm is active, the market's authority folds in the subroot (`auth/commitment.cuh`). The
subroot is a binary tree under `amoeba/tensor/worm-root/v2` over the active worms' leaves. With no worm active the
authority is what it is without the VM. The house worm's table digest stays an input of the state root
([state-commitments.md](state-commitments.md)).

```text
authority' = H(pad32("amoeba/tensor/auth-worm/v2") || authority || subroot)
worm leaf  = H("amoeba/tensor/worm-state/v2" || header || state)
```

**Across terms.** The bank is term-crossing state. A term's end exports it as a v2 section (`WVMBANK1`: the manifest
without staged parts, the market's v2 words, and every referenced code and weights blob once;
`worm_vm_section.py`, `coreb/carry.cuh`), and background checkpoints lay it out the same way. The next term's opening
carries it, and the opening digest binds it last. Staged parts are not carried: an upload that spans a term end is
sent again.

```text
pad32("amoeba/tensor/worm-vm-open/v2") || carried manifest head || max_tick_compute_units u64
|| the mark's oracle position u64 || initial_margin_bps u32
```

**Row proofs.** A v2 row is proven in a `TC/api-proof/v3` batch: the `TC/api-proof/v2` batch with 48 more bytes after
each entry's receipt leaf, namely the manifest head the row's leaf bound and, for a `WORM_TICK`, its number and time
(zero for other rows), from which a client that never had the tick's bytes rebuilds it (`core_b_row_proofs.cuh`,
`row_proofs.py`). A tick's placements are the leaves after the tick's, with its arrival and ring slot. The gateway
releases a v2 row only with its proof, as any row, and the shared-USDC relay rebuilds each range's whole receipt
tree, v2 rows and placements included, against the certified root.

### 6.8 On the AMBA spot market

The same VM runs on the AMBA spot market, a spot section of the unified engine, in builds with
`TC_UNIFIED_WORM_VM=1` beside `TC_WORM_VM=1` (profile `production-credit-vm-unified-house-worm`).
It is in production on the AMBA spot market since 17 December (its bank
opened then; the two worms below register once their owner is funded). What differs from a futures market:

| | Futures market | AMBA spot section |
|---|---|---|
| The bank | One a market, in its state | One in the engine, bound to the chain's own spot section by its opening |
| Opening | `TC_TERM_WORM_VM_OPEN` = `funds;allocations;units;margin_bps[;params]` | `TC_TERM_UNIFIED_WORM_VM_OPEN` = `market;units[;params]`: no funds, allocations or mark; margin 10,000. `market` is the chain's own id, the one the leader's `WORM_TICK` rows name |
| Stake | Bridged into the bank: `WORM_FUND` (kind 23), out by `FUNDS_OUT` | Held in the owner's row: `CASH` op 15 `STAKE` moves free AMBA into `funds[owner].available`, op 16 `UNSTAKE` moves `available` back. No `WORM_FUND` (kind 23 is the row's AMBA deposit) and no `FUNDS_OUT` (refused `MALFORMED`) |
| A row's free AMBA | | Its AMBA less what its orders reserve, its funds (available and unstaking) and its worms' stake. A `WITHDRAW` or an ask sees the hold |
| VM price of tick `t` | `t x 2,000` | `lo + t x step` of the section's grid, the same for every level the context shows |
| Position, equity | `net_lots`; collateral plus the position at the mark | `floor(amba / lot)`, never negative; USDC plus the AMBA at the mark |
| Mark | The oracle's `OP_ORACLE_PRICE` | The section's committed Meteora sample, as its nearest tick; no sample (or one off the grid): no mark, and every `WORM_TICK` and `WORM_REGISTER` is refused `NO_MARK` |
| Funding | The futures reserve rule | Fully paid: a bid's whole cost in USDC, an ask's whole size in AMBA; margin 10,000 only |
| The house | | The house's worm quotes inside the house's bounds (bids at most `min(target, ref)`, asks at least `max(target, ref)`, makers only), and places no bid while the breaker holds |

Kinds 19 to 22 keep their formats and rules, with the section's id as their header's market. Each applied one takes
the chain's next position and the section's; a `WORM_TICK` at chain position P (section position P_s, its tick id)
that places n orders takes P to P + n and P_s to P_s + n. Its leaf is the engine's: the unified event leaf over the
bound request (`v2 request` above) and the outcome's head at the section position, as it is: a tick's head counts its
batch's fills, and no fill records follow. Its reply row carries that section position in `control`, as a `TRADE` or
`CASH` row's does, and the engine's status (0); a placement j's leaf binds P_s. A `ROLL` that moves the grid moves
every worm order with it, and removes one its new grid has no tick for (a cancellation, settled into the worm's cost
basis).

**Carrying and checkpoints.** The bank's v2 section is the futures form with the words `units`, 0, 10,000, last in
the unified export after its record words; the next opening carries it after the sessions and the opening digest binds
it last, as on futures. Once the bank is open, the engine root binds it in place of the authority fold:

```text
engine root = H(pad32("amoeba/tensor/engine-worm/v1") || engine seal || live manifest head || subroot)
```

The live manifest is the carried one with the staged parts' ids. A checkpoint's layout (version 3) names the bank's
staging table, so the host forms that head from the snapshot.

**The gateway.** The routes are a futures market's: a client sends its signed kinds 19 to 21, and `CASH` 15 and 16,
through `POST /v1/l1/submit`, and `GET /v1/markets/{m}` shows the bank as `wormVm`, with `section` and `heldAmba` (each
owner's AMBA held for the bank). The gateway refuses `STAKE` and `UNSTAKE` on any other chain, a stake of USDC, and
`FUNDS_OUT`. Its replay follows the stake and the positions. It does not run the VM, so from the first applied tick its
book and rows lack the worms' fills and placements, as on a futures market.

**The AMBA spot market's own worms** (`worm_vm_sdk/amba_worms.py`; run by `service/amba_worm_pilot.py`):

| Worm | Id | Trades from | What it does |
|---|---:|---|---|
| House ladder | 9,999,901 | The house row (99999) | Up to 8 post-only levels a side at offsets from the mark (its weights), in four phases a tick: bids PLACE, MODIFY, asks PLACE, MODIFY; a PLACE only refills missing levels, a MODIFY moves a side whose mark or weights changed (the side moving away first, so the bids never cross the house's own old asks). The chain keeps every order inside the house's bounds |
| Arb | 9,999,902 | Its own row | Immediate-or-cancel only: buys an outside ask at least one tick under the mark, sells to an outside bid at least one tick over it. The house's bounds put every house ask at or above `ref` and every bid at or below it, and the mark is the tick nearest `ref`, so the arb can never fill against the house |

One owner account stakes both (10,000 AMBA each) and signs their controls. The pilot gives the ladder its weights from
the house's bounds and Meteora's executable prices (`house_maker.house_ladder`) as offsets from the mark, and the arb its
edges where a fill hedged on Meteora clears a margin. It uploads new weights only for a move of 3 ticks or more, at most
every 5 minutes and 400 times a term: every `UPDATE_WEIGHTS` charges at least 4,096 bytes of the owner's 2 MiB a term.
Between uploads the worms follow the mark by themselves. Without executable prices for 2 minutes the pilot pauses the
ladder and resumes it when they return. A worm stopped by faults or its breaker is resumed. `start.sh` runs the pilot
with `L1SVC_WORM_PILOT` (in place of `L1SVC_MM_BOT`). Checks: `test_amba_worms.py` (both worms on the reference with a
bound house), `unified_worm_fuzz.py` with `UWF_AMBA_WORMS=1` (the engine's code against its model),
`test_amba_worm_pilot.py`.

### 6.7 Where the code is

| Component | Where | What |
|---|---|---|
| Rust reference | `crates/tensor-worm-vm` (`#![forbid(unsafe_code)]`) | The machine: image parsing, the static verifier, the VM, precompiles and tables, the tick transition, the subroot. In `src/coreb/`, the Core B embedding: wire, staging, the registry with funds, allocations and bridged AMBA, the manifest, the tick adapter on Core B's grid, the placement leaves. Command line: `verify IMAGE`, `run IMAGE --mid --spread --imbalance --position --collateral --ticks`, `dump-coreb` (the differential bundle the CUDA code is checked against) |
| CUDA reference | `crates/tensor-gpu/kernels/worm_vm/` | The VM (`worm_vm.cuh`, `worm_precompiles.cuh`, `worm_luts.cuh`, `worm_abi.cuh`) and `coreb/`, the same rules as host and device headers (`coreb/API.md`): the bank, the tick in phases and on lanes, the leaves, the carried section. `worm_vm_selftest.cu`, `coreb/coreb_selftest.cu` and `coreb/carry_selftest.cu` check them |
| Execution module | `tests/testnet/cb/pinned/sink/` | A copy of the CUDA reference in `crates/tensor-gpu/worm_vm/`; the ordered effects in `crates/tensor-gpu/worm/worm_vm_auth.cuh` (kinds 19 to 22) and `worm_vm_fund.cuh` (kind 23); v2 proof heads in `worm_vm_proof.cuh`; the parse in `auth_wire.cuh`; the opening, read and export kernels in `tests/core_b_worm_vm.cuh` |
| Ordering module | `tests/testnet/cb/pinned/ordering/` | The leader's tick in `tests/core_b_external_api_receive.cuh` |
| Driver | `tests/testnet/cb/pinned/bundle/driver/` | `worm_vm_host.py` (the opening, the idle-tick arming), `worm_vm_section.py` (the carried section); on the spot section `unified_state.py` (the bank in the export and the opening) and `checkpoint_export.py` (its version-3 layout and the engine root's fold) |
| Gateway | `tests/testnet/cb/service/` | `service_market.py: WormVm` (the bank replayed from the gateway's own replies, `wormVm` in the market view), `service_wire.py: worm_vm_body` (the v2 body checks), `bridge.py` (the AMBA relay); on the spot section `service_unified.py` (the stake and the positions in the replay) |
| SDK | `worm_vm_sdk/worm_sdk.py` | `WormAsm` (an assembler), `pack_image`, and two compilers: `compile_mlp_market_maker` (dense i8 layers with a chosen activation and optional softmax) and `compile_tree_strategy` (integer decision trees) |

## 7. Not built

The house worm:

- Guard slots for other owners. The guard serves slot 0 only, set by configuration; other owners' worms run on the
  Worm VM v2.
- Take-over by another follower when a slot's home is silent. The home is fixed; if it stops, the slot stops
  quoting.
- Reading the proposed (not yet committed) state. It exists behind `TC_WORM_PROPOSED`, which production does not
  set.
- Lapse and jump-bound fail-safes, and a time-based `max_age`. The guard's `max_age` is in stream positions,
  because the chain has no agreed clock.
- Penalties for a leader that omits or delays sections. The placed sections record the sender's `seq` and card
  time, which is evidence, but nothing acts on it.

The Worm VM v2:

- Displacement when the registry is full. A full registry refuses a new worm; a larger stake does not evict a
  smaller one.
- Continuous fills on the tape. The snapshot's eight trades are v2 batch fills only. Continuous fills of a worm's
  resting orders reach its cost basis at the next tick but not the tape.
- AMBA releases outside the withdraw route. The gateway posts a `FUNDS_OUT`'s release only when it took the request
  through `POST /v1/l1/bridge/withdraw`. One sent through `POST /v1/l1/submit` applies on the chain and is paid only
  when a later release of the same owner, signed from Solana's released total, covers it.
- `tensor-view` replays kinds 19 to 22 through the reference crate but not kind 23, and it reads a VM-on market
  from its rows, not from its journals.
- The confidential-computing phase of the design (GPU trusted execution environments, attestation, encrypted
  transport) is design only.
