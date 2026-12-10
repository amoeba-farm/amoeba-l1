# State and its commitments

This document describes what state an Amoeba L1 market keeps, how that state is committed to a 32-byte state
root, how the root is kept up to date as events execute, and what a result certificate lets a verifier check.
Request formats are in [transactions.md](transactions.md). The rules that change the state are in
[markets.md](markets.md). Keys and the authority's key material are in [keys-and-identity.md](keys-and-identity.md).

The production code is the source of truth. The host-side reference implementations named here are plain Python
(`hashlib`, `struct`) and are checked against the cards' output.

## Status

| Part | Status |
|---|---|
| Market root `market-state/c2` (collateral rows, chunked price levels) | Implemented, production |
| Credit-line and oracle-total fields in the market header | Production-credit profile only (`TC_CREDIT=1`, `TC_ORACLE_CASH=1`) |
| Closed and Final market roots (`market-closed/b1`, `market-settled/c1`) | Implemented, production |
| Merkle authority (`authority/m1`) with opened, backup and deprecation wrappers | Implemented, production |
| State root `auth-state/w2` (with the worm table digest) | Implemented, production |
| Incremental ("kept") trees for the market and the authority | Implemented, production |
| Per-range receipt root, result certificates, row proofs | Implemented, production |
| Worm VM v2: the subroot fold `auth-worm/v2`, v2 event leaves, row proofs `TC/api-proof/v3` | Production in the VM-on profiles (`TC_WORM_VM=1`) |
| Transfer-section hash `xfer/state/v1` in the market header | Shared-USDC builds (`TC_MARKET_TRANSFER=1`, the `-transfer` profiles) |
| Spot market root `market-state/s2` over `accounts-leaf/s1` | The AMBA/USDC spot market's build (`TC_SPOT=1`) |
| Host replay of a full state to its state root | Implemented (`checkpoint_export.py: state_roots`) |
| Inclusion proofs for a single account row or price level | Supported by the format; no API serves them |
| Format 2's running transcript root and `event-leaf/v2` | Present in the source; not in production's state root |
| Maker-slot bank root (`auth-state/b1s`, `b2s`) | Absent from production builds |

## Notation and tree rules

- `H` is SHA-256. Integers are little-endian. Signed integers are two's complement.
- `D(name)` is the ASCII `name` zero-padded to 32 bytes. Every domain in this document is hashed this way.
- `||` is concatenation.

One node rule serves every Merkle tree except the price-level queues (`commitment/tree.cuh: node_hash, empty_hash`):

```text
node(l, r) = H(D("amoeba/tensor/merkle-node/v2") || l || r)
empty      = H(D("amoeba/tensor/merkle-empty/v2"))
```

`tree(d[0..n))` is the RFC 6962 section 2.1 tree hash with this node rule: `tree([]) = empty`, `tree([d]) = d`,
otherwise split at the largest power of two below `n`. Building it bottom-up and carrying an unpaired last node up
unchanged gives the same hash. Leaves are already hashes under their own domains, so a leaf can never be read as a
node or as another kind of leaf. For a power-of-two leaf count the tree is perfect.

## What a market holds

The state of one market on one validator is `auth.cuh: State`: the market (`tc.cuh: MarketState`), the authority,
the settlement record, the worm table and bookkeeping. Committed fields:

| Part | Fields | Committed through |
|---|---|---|
| Market header | `market` id, `executed` (positions used), `live` (resting orders), `total_collateral` | Market root |
| Credit line (credit builds) | `credit_owner` u32, `credit_limit`, `short_d`, `short_r` u64 | Market root |
| Oracle totals (oracle-cash builds) | `oracle_in`, `oracle_out` u64 | Market root |
| Account rows | per account: `net_lots` i64, `collateral` i64, `sent` u64, `received` u64 (32 bytes) | Accounts tree |
| Book | per side and tick: the FIFO of resting orders, each `(position u64, account u32, remaining u32)` | Level trees |
| Settlement record | `phase`, `source`, `n`, `value`, `k`, `s` | Closed and Final roots |
| Root cursors | per account: `next` u64, `exhausted` u32, `revoked` u64 | Authority |
| Sessions | per slot: `account`, active word, `id`, `granted_at`, key or key hash, nonce `top`, nonce `used` | Authority |
| Opened root | a hash chain over this term's `OPEN`, `OPEN_PAIR` and `ROOT_CHANGE` | Authority wrapper |
| Backup contexts | open SLH-DSA backup contexts | Authority wrapper |
| Deprecated schemes | a bit set | Authority wrapper |
| Worm table | house-maker slots and the oracle mark | Its running digest |
| Worm VM v2 bank (VM-on builds) | stake rules, funds, allocations, registered worms and their states, bridged AMBA, the v2 mark, the last tick | The subroot of the active worms in the authority, and the manifest head in every v2 event leaf ([worm.md](worm.md)) |
| Transfer section (shared-USDC builds) | the market's lanes to its peer markets ([markets.md](markets.md#usdc-between-markets)) | Its hash in the market header |

Not committed: slot numbers, free lists, links and best-price caches of the book, the per-account resting-order sums
(`tc.cuh: CoAgg`, rebuilt from the book), the receipt ring of recent results, the kept trees, scratch, and each
cursor's `keyed` and `opened` words. The book is committed as a logical FIFO, so where an order sits in memory never
changes a root.

Sizes in the production build (`tc.cuh`, `runtime/genesis.cuh`, `harden/build-sparse-arrival.sh`):

| Constant | Value | Meaning |
|---|---:|---|
| `TICKS` | 1,024 | Price levels per side |
| `ORDERS` | 4,096 | Resting-order slots per market (`TC_WIDE_BOOK=0`) |
| `ACCOUNTS` | 131,072 | Account rows per market (the power of two at or above `R`) |
| `R` (`ROOTS`) | 100,000 | Account slots with root cursors; requests name accounts below `R` |
| `S` (`SESSIONS`) | 131,072 | Session slots |
| `GROUP` | 16 | Accounts, prices, cursors or sessions per leaf |
| `CHUNK` | 32 | Resting orders per level chunk |

`TICKS`, `ORDERS`, `ACCOUNTS` and `GROUP` are hashed into every market root, so a root also names the shape it was
computed for.

## The market root

### Account leaves

```text
accounts_leaf(g) = H(D("amoeba/tensor/accounts-leaf/c1") || g u32
                     || for a in [16g, 16g+16): net_lots i64 || collateral i64 || sent u64 || received u64)
```

There are `ACCOUNTS / 16` = 8,192 leaves. Rows above `R` are always zero but are still hashed
(`commitment/market.cuh: accounts_leaf`).

### Price levels, in chunks

A level's FIFO is committed in chunks of 32 orders by queue rank, where rank 0 is the next order to fill
(`commitment/market.cuh: chunk_digest_v3, queue_root_v3, levels_leaf_v3`):

```text
chunk(side, p, c)  = H(D("amoeba/tensor/level-chunk/v3") || side u32 || p u32 || c u32 || n u32
                       || n x (position u64 || account u32 || remaining u32))
queue_node(l, r)   = H(D("amoeba/tensor/queue-node/v3") || l || r)
queue_root(side,p) = RFC 6962 tree of queue_node over the level's chunks in order; 32 zero bytes if the level is empty
levels_leaf(side,g)= H(D("amoeba/tensor/levels-leaf/v3") || side u32 || g u32
                       || for p in [16g, 16g+16): count u32 || queue_root(side, p))
```

Chunk `c` holds ranks `[32c, min(32c+32, count))`. Only the last chunk may be partial. The chunk index and the
level's count are both bound, so chunks cannot be reordered or dropped. Each side has `TICKS / 16` = 64 leaves.
Chunking changes only how the book is hashed. Matching is unchanged.

### Header (Open phase)

```text
market_root = H(D("amoeba/tensor/market-state/c2")
                || market u32 || executed u64 || total_collateral u64
                || [credit builds: credit_owner u32 || credit_limit u64 || short_d u64 || short_r u64]
                || [oracle-cash builds: oracle_in u64 || oracle_out u64]
                || [shared-USDC builds: H(D("amoeba/xfer/state/v1") || transfer section)]
                || TICKS u32 || ORDERS u32 || ACCOUNTS u32 || GROUP u32 || live u32
                || tree(accounts leaves) || tree(bid level leaves) || tree(ask level leaves))
```

Source: `commitment/market.cuh: market_root, market_root_stream`; `settle/commit.cuh: state_hash`. A market whose
book fails the structure check (`valid_book_structure`: pointers, tails, counts, cycles, free-list coverage) gets no
root, and then no state root.

### Closed and Final phases

Once a market is closed or settled ([markets.md](markets.md#settlement)), its root also binds the events that led
there (`auth.cuh: settle_phase_root`; `settle/commit.cuh: closed_hash_b, final_hash_b`;
`settle/chain.cuh: phase_market_root_b`):

```text
events      = H(D("amoeba/tensor/node-events/b1") || term genesis id || market u32
                || first u64 || count u64 || tree(event leaves at positions first .. first+count-1))
closed_root = H(D("amoeba/tensor/market-closed/b1") || market_root (Open form) || n u64 || events)
final_root  = H(D("amoeba/tensor/market-settled/c1") || market u32 || executed u64 || events
                || TICKS u32 || ORDERS u32 || ACCOUNTS u32 || GROUP u32
                || n u64 || source u8 || value u64 || k u64 || s u64 || total_collateral u64
                || [credit fields] || [oracle fields] || [transfer-section hash]
                || tree(settled leaves))
settled_leaf(g) = H(D("amoeba/tensor/settled-leaf/c1") || g u32 || the 16 rows' 512 bytes, as account leaves)
```

`first` is one past the position of the node the state was based on (`State.settle.base`), and `count` runs to
`executed`. A Final market has an empty book, so its root carries no level trees and no `live` count.

The transfer-section hash (`transfer.cuh: hash`) covers the market's whole shared-USDC section as its bytes lie.

### The spot market

The AMBA/USDC spot market ([markets.md](markets.md#the-ambausdc-spot-market)) has two-asset rows of 48 bytes and its
own header (`commitment/market.cuh: accounts_leaf, spot_header, market_root`). Its levels are the chunked levels
above.

```text
spot_leaf(g) = H(D("amoeba/tensor/accounts-leaf/s1") || g u32
                 || for a in [16g, 16g+16): base i64 || quote i64 || base_received u64 || base_sent u64
                                            || quote_received u64 || quote_sent u64)
market_root  = H(D("amoeba/tensor/market-state/s2")
                 || market u32 || executed u64 || total_base u64 || total_quote u64
                 || grid_lo u64 || grid_step u64 || grid_lot u64
                 || roll_lots[0] u64 || roll_lots[1] u64 || roll_ticks[0] u64 || roll_ticks[1] u64
                 || TICKS u32 || ORDERS u32 || ACCOUNTS u32 || GROUP u32 || live u32
                 || tree(spot leaves) || tree(bid level leaves) || tree(ask level leaves))
```

`roll_lots` and `roll_ticks` are the term's roll input, each a u128 as its low and high words. The spot build has
neither the worm guard nor the VM, so its state root is the `auth-state/b2` form (below). A spot market never
settles. Its other layouts are its own:

- the next opening's digest starts with `D("amoeba/dev-service/opening/s1")` and binds the rolled grid, each root's
  six row words and the orders the rolled grid places (`core_b_spot.cuh: opening_market`);
- its state export's market words start with the mark `SPOTMKT1` (`core_b_spot.cuh: export_market`);
- its background checkpoint layout carries, after the mark `SPOTCKP1`, where both totals, the grid and the roll input
  lie, so a host hashes the root from the snapshot alone (`core_b_spot.cuh: checkpoint_layout`);
- its compressed market image sets feature bit 8192, so a spot image never loads into a futures build, nor the
  reverse (`market_compress.cuh: FEATURES`).

## The authority

```text
roots_leaf(g)    = H(D("amoeba/tensor/auth-roots/m1") || g u32
                     || for a in [16g, 16g+16): next u64 || exhausted u32 || revoked u64)   (zeros for a >= R)
sessions_leaf(g) = H(D("amoeba/tensor/auth-sess/m1") || g u32
                     || for i in [16g, 16g+16): account u32 || active_word u32 || id u64 || granted_at u64
                        || key (32) || nonce_top u64 || nonce_used u64)                    (zeros for i >= count)
authority        = H(D("amoeba/tensor/authority/m1") || R u32 || session_count u32
                     || tree(roots leaves) || tree(sessions leaves))
```

Source: `auth.cuh: auth_roots_leaf, auth_sessions_leaf, auth_m1_root, seal`. Both trees have
`auth_leaf_count(n)` leaves: the smallest power of two, at least 2, that covers `ceil(n / 16)`. With `R` = 100,000
and `S` = 131,072 that is 8,192 leaves each. Sessions are hashed in slot order. `active_word` is
`active | mark << 8 | way << 16`, where `mark` is the session's signature scheme and `way` the slot of its Falcon key
in the validator's key table. Both are zero for an Ed25519 session (`auth.cuh: session_active_word`). For a Falcon
session, `key` is `H(Falcon public key)`.

Three optional wrappers follow, each applied only when its input is non-empty, in this order (`auth.cuh: seal`):

```text
authority = H(D("amoeba/tensor/auth-opened/v1") || authority || opened_root)   if opened_root != 0
authority = H(D("amoeba/tensor/auth-backup/v1") || authority || backup_root)   if a backup context is open
authority = H(D("amoeba/tensor/auth-deprec/v1") || authority || deprecated u32) if a scheme is deprecated
```

In VM-on builds (`TC_WORM_VM=1`) a fourth wrapper applies last, while at least one Worm VM v2 worm is active:

```text
authority = H(D("amoeba/tensor/auth-worm/v2") || authority || subroot)          if a worm is active
```

The subroot is a tree over the active worms' headers and persistent states ([worm.md](worm.md), section 6.6). With
no worm active, the authority is what it would be without the VM (`auth/commitment.cuh`).

The opened root starts at 32 zero bytes in each term. Each applied `OPEN` steps it as
`H(D("amoeba/tensor/opened/v1") || root || account u32 || H(Falcon key))`. `OPEN_PAIR` and `ROOT_CHANGE` step it with
domains `opened-pair/v1` and `root-change/v1`, followed by the SLH-DSA key (`auth.cuh: opened_step, pair_step`). The
state does not hold the opened keys' bytes. It binds them through this chain.

## The state root

```text
state_root = H(D("amoeba/tensor/auth-state/w2") || term genesis id || market_root (in its phase)
               || authority || worm_digest)
```

Production builds compile the worm guard (`TC_WORM_GUARD=1`), so the worm table's running digest is the fifth
input. Without it the root is `H(D("amoeba/tensor/auth-state/b2") || genesis id || market_root || authority)`
(`auth.cuh: seal`). The worm digest moves with every slot record a worm event writes:
`digest' = H(D("amoeba/tensor/worm-table/v1") || digest || slot u16 || slot record)`. Setting the oracle mark moves it
too (`worm.cuh: slot_changed, mark_changed`; [worm.md](worm.md)).

The state root contains no transcript of past events. History is bound by the range anchors, which commit the
ordered requests ([transactions.md](transactions.md#leader-side-ranges-and-order-roots)), and by each range's
receipt root in its certificate (below).

`auth.cuh: commitment` is the definition. It hashes everything from the state's bytes and reads nothing kept.
`auth.cuh: commitment_kept` must give the same 32 bytes, and the test fixtures compare the two.

## Keeping the root incrementally

Production computes the state root after every executed range from kept trees, not from scratch
(`commitment/market.cuh: MarketTrees, Kept, market_root_kept, apply_event_kept`; `commitment/tree.cuh: Tree,
tree_refresh`).

- **Kept trees.** Each of the three market trees keeps all its interior nodes in heap order (`nodes[1]` is the root,
  leaf `g` is `nodes[G + g]`), with a dirty bit per leaf.
- **Marking.** Every write to a row or a price level records the account or `(side, price)` in a `Touched` bitmap
  (`tc.cuh: wrote_account, wrote_level`). `kept_mark` turns those bits into dirty leaves.
- **Refresh.** `tree_refresh` rehashes only the dirty leaves, then only the ancestors of rehashed nodes, level by
  level. With 8,192 account leaves, a changed leaf costs 13 node hashes.
- **Validity tag.** Kept trees are used only while they describe the state they are applied to. A state based on a
  node gets a version tag `H(D("amoeba/tensor/kept-version/b1") || node id || serial u64)` in `MarketState.digest`
  (`auth.cuh: set_version`). Kept trees carry the tag and the `executed` count they describe (`kept_follows`). Trees
  that do not match are rebuilt whole from the state. Getting this wrong costs time, not correctness. The tag is never
  committed.
- **Authority.** The authority trees are refreshed by comparing a state with its parent: every cursor or session that
  differs marks its leaf, then the changed leaves and their ancestors are rehashed on the grid
  (`auth.cuh: refresh_auth_forest`).
- **Imports.** An import that empties or settles the book resets the kept market trees, and the next root rebuilds
  them (`chain_auth.cuh: apply_import`).

None of this bookkeeping is hashed. Two validators may keep it differently and must still produce the same root.

## Per-range commitments

Execution runs one range at a time. For each executed range the execution module writes a result
`(position, node, state_root, receipt_root)` (`core_b_result_board.cuh: Slot`; `core_b_exec.cuh`):

- `position` and `node`: the range's anchor position and anchor id ([transactions.md](transactions.md#leader-side-ranges-and-order-roots)).
- `state_root`: the state root after the range's last event.
- `receipt_root`: the RFC 6962 tree (`merkle-node/v2`) over the receipt leaves of the range's **applied** requests in
  position order, or `empty` for a range with none.

```text
request_id   = H(D("amoeba/tensor/request/v1") || header || body)
event_leaf   = H(D("amoeba/tensor/event-leaf/b1") || request_id || fills || outcome_head)
receipt_leaf = H(D("amoeba/tensor/receipt-leaf/b1") || event_leaf || arrival u64 || ring_slot u32)
fill         = maker_position u64 || maker_account u32 || price u32 || qty u32 || 0 u32           (24 bytes)
outcome_head = position u64 || status u8 || reason u8 || 0 u16 || fills u32 || filled u32
               || rested u32 || notional u64                                                      (32 bytes)
```

Source: `tc.cuh: apply_event, leaf_begin`; `commitment/format_b.cuh: event_leaf, outcome_head, receipt_leaf`. Fills are
hashed in the order they occur. Other event kinds use the same leaf form:

- **Control events** (grants, revocations, backup steps) have no fills. Their head is
  `(position, status 2, reason 0, fills 0, filled = kind, rested = control result, notional 0)`
  (`auth.cuh: control_leaf`).
- **Cash and import events** have no fill records. Where they report an amount in `fills` and `filled` (a credit
  shortfall or a withdraw recovery, [markets.md](markets.md#credit)), the leaf binds the head as it is
  (`settle/chain.cuh: finish_credit_event`).
- **Worm VM v2 rows** (kinds 19 to 23, VM-on builds) are control events (status 2, `filled` = kind, `rested` = the
  row's code) whose leaf binds the bank's manifest head after the row in place of the plain request id. A
  `WORM_TICK` applied at position P that placed n orders also gives each position P + j (1 <= j <= n) a leaf, with
  the tick's arrival and ring slot (`worm_vm_auth.cuh: worm_vm_leaf_at`; `coreb/leaf.cuh`):

```text
v2_request_id = H(D("amoeba/tensor/worm-vm-leaf/v2") || request_id || manifest head after the row)
placement(P,j)= H(D("amoeba/tensor/event-leaf/b1") || H(D("amoeba/tensor/worm-vm-place/v2") || P u64 || j u32)
                  || outcome_head(P + j, status 2, reason 0, fills 0, filled 22, rested j, notional 0))
```

`arrival` and `ring_slot` are the arrival number and receive slot the leader assigned. They are bound so a receipt
also records the ordering audit's inputs.

## Result certificates

Each validator signs the result of each range it executed with its hot key (Ed25519)
(`core_b_result_certificate.cuh`):

```text
message (204 bytes) = D("amoeba/tensor/result-cert/v1") || chain id (32) || term genesis id (32) || market u32
                      || position u64 || node (32) || state_root (32) || receipt_root (32)
```

Validators exchange these votes. Signers of one identical result whose committee weight reaches the term's quorum
form a certificate. The quorum is `total - floor((total - 1) / 3)`, more than two thirds of the weight
(`core_b_term_prefix.cuh: term_quorum`). Two different results of one range therefore cannot both be certified. A
validator whose own result differs from a certified one stops voting.

The leader sends the certificate to clients as `TC/api-cert/v1` (`service.py: verify_certificate`):

| Offset | Size | Field |
|---:|---:|---|
| 0 | 16 | `"TC/api-cert/v1"` |
| 16 | 4 | `k` (range index in the term) |
| 20 | 4 | signer mask |
| 24 | 4 | `n`, the number of signatures |
| 28 | 4 | market |
| 32 | 32 | chain id |
| 64 | 32 | term genesis id |
| 96 | 8 | position |
| 104 | 32 | node |
| 136 | 32 | state root |
| 168 | 32 | receipt root |
| 200 | 68 x n | `signer u32 || signature (64)`, signers strictly increasing |

To check it: the signers must match the mask, their weights must reach the quorum, and every signature must verify
under that validator's hot key as granted in the term's genesis authority. Any bad signature refuses the whole
certificate. Hot keys and their grants are described in [keys-and-identity.md](keys-and-identity.md).

### What a certified root lets a verifier check

- **A reply row.** With the row's request, the row and its proof, a client recomputes the receipt leaf and checks it
  under `receipt_root` (next section). The leader alone cannot invent or alter a row.
- **The whole state.** Given a state export, anyone can recompute the state root and compare it with a certified
  one. `checkpoint_export.py: state_roots` does this on the host from the export's words. The service accepts a
  recovery checkpoint only when its recomputed root equals a certified root.
- **A replay.** Given the ordered request bodies, whose order roots and anchors are bound by `node`, and the opening
  state, a verifier re-executes and checks each range's state root and receipt root against its certificate.
- **One account or one price level.** The format supports a short proof: the account's 16-row leaf group, 13 sibling
  hashes, the other header fields and trees of the market root, the authority, the worm digest and the genesis id.
  No production API serves such proofs today.

A certificate does not by itself prove that the chain's history is final. Finality comes from the consensus
certificates on the range anchors ([consensus.md](consensus.md)). How a client checks a reply end to end is in
[receipts.md](receipts.md).

## Row proofs

With `TC_ROW_PROOFS=1` (production), the leader sends each applied row's proof before the range's replies.
Refused rows have no leaf and no proof. The datagram formats are defined in `core_b_row_proofs.cuh` and checked in
`row_proofs.py`.

**Per-row form, `TC/api-proof/v1`** (one or more parts; header 64 bytes):

```text
tag (16) | k u32 | row u32 | part u16 | parts u16 | leaf u32 | leaves u32 | ring_slot u32 | arrival u64
| fills u32 | fill_first u32 | fill_count u32 | depth u32
| fill_count x fill (24) | depth x 32 (audit path, leaf to root; part 0 only)
```

**Batched form, `TC/api-proof/v2`** (the default). It carries one client's rows within a window of 256 consecutive
rows, as many as fit a datagram:

```text
tag (16) | k u32 | leaves u32 | rows u16 | nodes u16 | 0 u32
| rows x (row u32 | leaf u32 (rising) | ring_slot u32 | fills u32 | arrival u64 | receipt_leaf (32) | fills x fill)
| nodes x 32 (a multi-proof)
```

The multi-proof is consumed level by level from the leaves up, left to right within a level. A known node pairs
with its known sibling if there is one. Otherwise it takes the next proof node as its sibling, unless it is a level's
last node with no sibling, in which case it goes up unchanged (`row_proofs.py: multiproof_root`). Each datagram
stands alone. A row too large for a batch (about 29 fills or more) goes in the v1 form.

**Worm VM v2 rows, `TC/api-proof/v3`.** A v2 row's leaf binds the manifest head, which neither the reply row nor a
v2 batch carries. The leader proves a client's v2 rows in their own batches, tagged `TC/api-proof/v3`: the v2 batch
with 48 bytes after each entry's `receipt_leaf`, `manifest head (32) | number u64 | time u64`. Number and time are a
`WORM_TICK`'s nonce and leader-stamped time, from which its client rebuilds the tick row
(`row_proofs.py: leader_row_request`); they are 0 for any other row. A tick's placements are the leaves that follow
the tick's in the tree (`core_b_row_proofs.cuh`).

**Check** (`row_proofs.py: verify_row`):

1. The row is 68 bytes, its admission is `APPLIED`, and its first 32 bytes equal `H(request)`.
2. The row's kind is the request's kind. For a control row, `filled == kind` and `rested == control`. An applied v2
   row has status 2, control 0 and `filled == kind`; its code is in `rested`. (On the spot market kind 23 is an
   amount row, not a v2 row.)
3. Rebuild `outcome_head` from the row's position, status, reason, fills, filled, rested and notional. For a trade,
   the head's `fills` must equal the number of fill records.
4. `event_leaf` from `request_id(request)`, the fills and the head; for a v2 row, from `v2_request_id` with the
   entry's manifest head. Then `receipt_leaf` with the proof's arrival and ring slot.
5. For v2 and v3, the leaf must equal the entry's `receipt_leaf`, and the datagram's leaves and nodes must rebuild the
   certified `receipt_root`. For v1, the audit path from index `leaf` in a tree of `leaves` must give that root.

## Reference implementations

| Purpose | Host code |
|---|---|
| Market, authority and state root from a state export | `checkpoint_export.py: state_roots, snapshot_roots` |
| Row proof checks, multi-proofs | `row_proofs.py` |
| Leaf and tree rules | `commitment_v2_model.py`, `format_b_model.py`, `chunked_levels_model.py` |
| Fixed vectors pinned to the cards | `row_proof_vectors.json`, `checkpoint_root_vectors.json` |

## Superseded forms still in the source

The kernel sources keep earlier formats behind build switches. Production builds use none of them, but readers of
the code will meet them:

- `market-state/v2`, `accounts-leaf/v2`, `levels-leaf/v2`: format 2. It has a running stream digest in the market
  header, 16-byte `{net_lots, cash_ticks}` rows and unchunked levels.
- `transcript/v2`, `event-leaf/v2` and `auth-state/v2`: a state root that bound a position-addressed transcript tree.
  Format B replaced the transcript with per-node event roots and per-range receipt roots.
- `authority/v3`: a flat authority hash over all cursors and sessions in grant order. Production uses the Merkle
  form `authority/m1`.
- `market-state/b1`, `b2`, `c1`; `auth-state/b1`, `b2`: intermediate labels for builds without collateral, chunked
  levels or the worm guard.
- `state_commitment.cuh` (`amoeba/tensor/v1/market-state`): the first prototype's single-hash commitment.
