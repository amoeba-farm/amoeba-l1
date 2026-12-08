# The worm: maker slots

A **worm** is a market-making model that runs on the validators' GPUs, next to the order book, so it can quote
without a network hop. The maker slot is its place on the chain: an owner account, a home validator, the id of
its model, and the limits its quotes must respect.

There are two designs, and they differ in what consensus checks:

| | Live design (in production) | Worm VM v2 (specified, not in production) |
|---|---|---|
| What runs the model | A model runtime outside consensus, on one validator | An integer virtual machine that every validator runs identically |
| Arithmetic | Floating point allowed (fp16 tensor-core matrix products) | Integers only, exactly specified |
| What validators agree on | The quotes the model output, checked against an exact **guard** | The VM's execution, its state and its orders |
| Who can run a worm | Slot 0 only, the house worm, set by configuration | Staked owners (designed; not built) |

This document covers the live design (sections 1 to 5), the Worm VM v2 (section 6), and what is not built
(section 7). Market rules are in [markets.md](markets.md); request formats in [transactions.md](transactions.md).

## 1. What is in production

The production profiles build with `TC_WORM_VIEW=1` and `TC_WORM_GUARD=1` and require the house worm
(`service.house_worm: true`). One slot is used:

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
two-sided; otherwise the market's oracle mark; with neither, its anchor tick 512 (and then the guard keeps
nothing, because the guard has no reference). Level l sits l + 1 ticks out with 10(l + 1) lots. It leans against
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

**The reference R** is the outside midpoint, `floor((best outside bid + best outside ask) / 2)`, when both sides
have an order that is not the slot owner's. Otherwise it is the market's oracle mark, if the mark was applied at
most `max_age` positions ago. Otherwise R is absent and the slot withdraws.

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

The Worm VM v2 is a specified execution mode in which every validator runs each admitted worm once per certified
market tick, with integer arithmetic only, so the worm's execution itself is consensus. It is **not wired into
production**. This section summarizes its specification; the byte-level contract (record layouts, opcode table,
lookup tables and conformance vectors) is the specification itself.

### 6.1 The specification in brief

| Part | Summary |
|---|---|
| Tiers | Tier 1: code and weights up to 32,768 bytes, state 4,096, scratch 16,384, 65,536 units per invocation, compute weight 1. Tier 2: 262,144, 16,384, 49,152, 262,144 units, weight 4. Both: 8 intent slots |
| Upload image | `WormHeader` (152 bytes) `|| code || weights`. Code and weights hashes are SHA-256 of `amoeba/tensor/worm-code/v2` and `amoeba/tensor/worm-weights/v2` followed by the bytes |
| Machine | 16 64-bit registers; four memory regions (context read-only, weights read-only, persistent state, scratch) selected by address bits 31..30; loops through a hidden stack of depth 4 |
| Instructions | 8 bytes each; arithmetic, saturating and Q16 arithmetic, compares, loads and stores, forward jumps, bounded loops, `EMIT_ORDER`, `PRECOMPILE`, `HALT`. Every program is verified statically before upload is accepted |
| Precompiles | `MATMUL_I8`, `LUT_ACT` (ReLU, GELU, SiLU, sigmoid, tanh tables given as bytes), `SOFTMAX_Q`, `TREE_EVAL` |
| Meter | Each instruction has a fixed cost in units; running out faults. A fault rolls back the worm's state and discards its intents |
| Tick | Drawdown breakers; ranking by stake per compute weight; admission until the tick's unit capacity is used; intent validation with position and funding checks; one uniform-price batch auction per tick with a defined fill order |
| Commitment | A per-market subroot over all active worms' headers and states (`amoeba/tensor/worm-state/v2`, `amoeba/tensor/worm-root/v2`) |
| Vectors | Appendix B: instruction boundaries, precompiles, admission, rollback, auction, roots |

The specification names `sm_89` as its target and Rust as the offline reference.

### 6.2 Reference implementations

| Component | What it implements |
|---|---|
| `tensor-worm-vm` (Rust crate, `#![forbid(unsafe_code)]`) | The whole specification: image parsing, the static verifier, the VM, precompiles and tables, the tick transition (ranking, admission, intent validation, the batch auction) and the subroot. A command-line tool with `verify IMAGE` and `run IMAGE --mid --spread --imbalance --position --collateral --ticks`. Tests in `tests/machine.rs` and `tests/market.rs` |
| `worm_vm/` CUDA kernels (`worm_vm.cuh`, `worm_precompiles.cuh`, `worm_luts.cuh`, `worm_abi.cuh`) | The verifier (`verify_bytecode`) and the per-invocation VM. `tc_worm_vm_tick` runs one block of 32 threads per admitted worm on a frozen market snapshot. Ranking, the auction and the subroot are not in the CUDA code |
| `worm_vm_selftest.cu` | Replays the conformance vectors on the host (`TC_WORM_VM_HOST_ONLY`) or on a GPU (`--gpu`); reads vector bundles (`WVMVEC01`) |
| `worm_sdk.py` (Python SDK) | `WormAsm` (an assembler), `pack_image`, and two compilers: `compile_mlp_market_maker` (dense i8 layers with a chosen activation and optional softmax) and `compile_tree_strategy` (integer decision trees) |

### 6.3 What the v2 work does not include

- No path from the chain to the VM: no registration request, no tick input built from a committed range, no
  subroot in the market's state root.
- The confidential-computing phase described in the specification (GPU trusted execution environments,
  attestation, encrypted transport) is design only.

## 7. Not built

These are designed in the maker-slot specifications but are not in production:

- Staked slots for other owners: registration, stake, the slot minimum, ranking by stake, eviction, compute
  budgets by stake. Only slot 0 exists, by configuration.
- Activation requests and model swaps by an owner on the chain.
- Take-over by another follower when a slot's home is silent. The home is fixed; if it stops, the slot stops
  quoting.
- Reading the proposed (not yet committed) state. It exists behind `TC_WORM_PROPOSED`, which production does not
  set.
- Lapse and jump-bound fail-safes, and a time-based `max_age`. The guard's `max_age` is in stream positions,
  because the chain has no agreed clock.
- Penalties for a leader that omits or delays sections. The placed sections record the sender's `seq` and card
  time, which is evidence, but nothing acts on it.
