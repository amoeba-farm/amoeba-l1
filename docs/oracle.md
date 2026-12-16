# The oracle on the L1

This document describes how the Amoeba L1 runs its oracle: the two lists, how their events are ordered by the
chain, node time, how index values enter, users' own oracle calls, oracle cash, the Heads arithmetic, and the
inputs a market's settlement takes.

Production code is the reference. Symbols are cited as `file: symbol`. Status markers:

- **Production**: built and used by the production profile.
- **Built, unused**: in the code, not on the production path.
- **Designed**: specified, not built.

All integers are little-endian. `H` is SHA-256. `pad32("text")` is the text zero-padded to 32 bytes.

## 1. Where the oracle runs

The oracle's rules run **on the CPU**, in one oracle service per validator (`tensor-oracle-svc`, from the Rust model crate
`tensor-model`). This is the one place where protocol rules run on a host CPU. The cards never interpret oracle data.
They touch the oracle in two ways only, both with request kinds they already execute:

- **Notes** (section 4). Each validator's service declares "I hold batch D" with four ordinary signed cancels from
  its own note account. The chain orders them like any request. Their order in the committed stream is the order of
  the oracle's events.
- **Imports** (section 6). Values the market needs (close, settle, oracle price, oracle payouts) enter as unsigned
  import requests. Each card admits an import only if its own validator's service wrote the same row into the card's
  ring. The house's revenue (section 8) is the one import the card computes itself, with no ring row.

So agreement on the oracle comes from the market chain's consensus (the notes) plus determinism (every service
applies the same batches in the same order and derives the same rows). A service that diverges writes different
rows, and its card then refuses the leader's import.

| Part | Code |
|---|---|
| Both lists and their rules | model crate (`tensor-model`): modules `oracle`, `stake`, `lists`, `service` |
| Notes, batch acceptance, ring rows | `pipe.rs` (`Pipe`) |
| Users' calls | `user.rs`, `user_json.rs` |
| Index intake | `intake.rs` |
| Board definitions | `board.rs`, the files in `model/boards/` |
| The house's revenue sender | `house_revenue.py` |
| Service binary | `tensor-oracle-svc.rs` |
| Gateway transport (starts services, relays notes, imports and calls) | `oracle_gateway.py` |
| Index reporter | `index_feed.py` |
| Card side: import admission and the ring | `chain.cuh` (`RingRow`, `Ring`, `ring_check`), `chain_auth.cuh` (`apply_import`) |
| Shared arithmetic | `heads` crate (`ameba_oracle_heads`) |

## 2. The two lists

The oracle's state is two replicated lists, held by every service.

**The staking list** (`stake.rs`) holds AMBA and where each account points it. It trades nothing.

| Event | Effect |
|---|---|
| `Stake` | AMBA becomes free stake |
| `Unstake` | Free stake becomes AMBA again, at once |
| `Point` | Free stake is pointed at a target |
| `Settle` | Brings one account's pointing at one source in line with the oracle list (returns released stake, moves slashed stake to the held pot, moves taken stake to the award pool) |
| `Collect` | Credits an account the AMBA the oracle list awarded it, refused while the award pool is short |
| `FromPool` | AMBA the credit pool sent this list becomes the account's AMBA (section 8, "AMBA from the credit pool") |
| `ToPool` | The account's AMBA (not staked) goes back to the credit pool |

Per account and target the list keeps four totals that only grow: `pointed`, `returned`, `slashed`, `taken`.
Slashed AMBA goes to a held pot and is never paid out. The only built target is an oracle source. Validators and the
vault as staking targets are **designed** (`validators.rs` models them; no production path uses it).

**The oracle list** (module `oracle`) is the Solana oracle's rules ("Heads v2"; its arithmetic is in `heads/`) re-hosted with the
changes the L1 needs: no Solana types, no AMBA custody (a delegation admits stake the account pointed in the staking
list), slashed stake and forfeited bonds held instead of burned, node time instead of block time. For each account
and source it keeps the totals `admitted`, `released`, `slashed`, `taken`, and per account `awarded`. Everything else
about a delegation (weight over time, cooldown, escrow) is Heads' own bookkeeping.

**Each list changes only itself.** An event may name a position of the other list and read that list's state there
(`lists.rs`). Every cross-read is of a total that only grows, so an old position can only make an event do less.

**No council, no operator** (`stakers.rs`). The live genesis runs the oracle list in its stakers form:

- a challenge opens a **ruling case**; stakers vote with their staked AMBA at a snapshot; the decision applies
  Heads' ruling;
- a period past expiry and unsettled may get a **value case**: the decided value is the stake-weighted median of the
  votes (`heads::median::weighted_median`);
- what an operator used to decide (boards, items, components, parameters, the ruling deadline) is a **proposal**
  case;
- the calendar is automatic: each board's next quarterly period is opened and its contract listed at the first node
  at or after their time.

The legacy council and operator paths stay in the model for older tests; a stakers genesis refuses both.

**Money in the lists.** AMBA in the staking list and cash in the oracle list start as counters set by the lists'
genesis. Real money enters two ways: oracle cash moved in from a market (section 8), and AMBA moved in from the
credit pool, bridged or carried over (section 8, "AMBA from the credit pool").

## 3. Node time

Each oracle node carries one time, whole UTC seconds. The time is **leader-stamped**: the service that forms a
batch stamps each oracle node with its own clock, or with the parent's time if the parent was stamped ahead
(`time.rs: stamp`). The lists refuse a node earlier than its parent. Rules read only the node's time; replay reads
the recorded time, never a clock.

A follower's service notes a batch only if no oracle node in it is stamped later than its own clock plus
`tolerance_ms` (`pipe.rs: Pipe::note`). The tolerance is a parameter of the services' configuration
(`tolerance_ms`); the gateway's default is a test value. The service's clock is the host clock, a stand-in for a
validator-owned clock. Node time is not on the cards in the production build.

Nothing happens in an empty node. What falls due (a claim's finalization, a listing, a close at expiry, a
settlement) is done at the next node with a later time, before that node's own events. Anyone may send `Poke`, an
event that only moves time.

## 4. Ordering: batches and notes

**Batches.** The service that forms batches gathers pending events (users' calls, deposits, the index intake),
cuts them into nodes, stamps oracle nodes with its clock, and serializes `{seq, prev, nodes}` with borsh. The batch
digest is `H` of those bytes. In the production deployment the batch former is fixed: validator 0's service runs
with `--leader` (`oracle_gateway.py`). Leader rotation for the oracle lists is not built.

**Notes.** A validator's service notes a batch with four cancels from its note account (`pipe.rs: notes`):

| Field | Value |
|---|---|
| Kind | `TRADE` (3), signed by the note session's Ed25519 key |
| Op, side | `OP_CANCEL`, `BID` |
| Price | `NOTE_PRICE + i` for piece i = 0..3 (`NOTE_PRICE` = 0) |
| Target | Bytes `8i .. 8i+8` of the digest |
| Nonce | Consecutive session nonces |

The note account never rests an order, so each cancel is a market rejection: it takes a stream position and
changes no book or balance. Each validator's note account is a genesis root holding no collateral, and its note key
and weight are fixed in the services' configuration (`NoteKey`).

**Acceptance.** Each service reads the committed stream (relayed by the gateway as a feed of (position, request)
records). It checks each note piece's signature itself (`note_signed`); a forged piece counts for nothing. Pieces
must arrive in order 0..3 per validator, or that note is dropped. A batch is **accepted** at the committed position
where the notes of distinct validators holding it first reach the quorum weight. Services apply accepted batches in
acceptance order, fetching bytes they lack from any holder and checking them by digest.

**When a service notes a batch** (`Pipe::note`): it holds bytes that decode as the next batch on what it applied; no
oracle node is stamped beyond its clock plus the tolerance; and every event that names a user account is backed by
that user's call note (section 7). Before sending its notes it posts to its ring the rows applying the batch will
produce, so its card can admit the imports that follow.

**What the batch former can and cannot do.** It can reorder or delay events, or leave them out. It cannot get a
batch accepted that a quorum of services refuses to note, and it cannot apply an event twice (an event's id is
applied once). It cannot forge or alter a user's call (section 7). Events signed by identities that are not user
accounts (the index reporter's fetcher and keeper, and the stakers named in the lists' genesis) are **not
signature-checked** by the services: the model takes their signers as given, and followers accept them from the
batch former as long as they name no user account (`user.rs: CallNotes::backs`). The batch former is therefore
trusted for those identities' events, which include stakers' votes on ruling and value cases.

**Built, unused.** The kernels also contain a dedicated list stream (`TC_LIST_STREAM`: a reserved market id
`0x4C495354`, list rows with op 6 that carry batch digests). The production oracle orders its events with notes on
each market chain instead.

## 5. How index values enter

The index reporter (`index_feed.py`) reads a source every cycle and writes each market's inbox: a `seq` line, then
`TICKER VALUE TS` lines (value at 6 decimals, TS the source's own time). Sources are a public index API, a JSON file,
fixed values (each read a fresh print stamped by the leader's clock), or each market's board definition (below),
every source read by its own fetch kind (`index_feed.FETCHERS`: `cfm`, `file`, `fixed`). The production profile
requires a live feed (`oracle_feed`); which source it reads is the operator's `--oracle-feed`.

### Board definitions

What a board measures is data, not code: a board definition (`amoeba.l1.board.v1`, `board.rs: BoardDef`) is a JSON
file naming the product, its quarter, whether the board is locked, every Heads parameter (no hidden defaults), the
items (the basket: key, bucket id, weight in basis points, the Spot/Contract/LTA mix, one sentence per channel) and,
for a locked board only, the sources posted at the start (key, item, channel, name, sealed spec, and how a fetcher
reads it). The rules' own checks run when the file is read. `BoardDef::setup` turns it into ordinary calls
(`InitBoard`, `Seal`, `SetComponent`) that the lists' genesis applies (`feed.rs`). The gateway adopts a market's
board by product and quarter (`oracle_gateway.py: board_for, adopt_board`), keyed by the file's SHA-256.

**A board per quarter.** A definition's contract expires at the end of its quarter (`BoardDef::expiry`), and a board
runs only inside its quarter: each quarter starts fresh, with its own board, heads, delegations and reserve. A
quarter's market can be listed ahead of the quarter. Its board then takes heads, sources, claims and stake from the
listing, while trading waits for the quarter to start ([markets.md](markets.md)).

| Boards (`model/boards/`) | Kind | Content |
|---|---|---|
| `ramx.cfm.v1.json`, `nandx.cfm.v1.json` (2026-Q4) | Locked | The Solana markets' CFM basket, one item per row at its weight, Spot only, one source per row whose spec is the row's definition, written by `from_cfm_registry.py`. Claims carry no bond. The services back no user call on the market but `CashOut` (`user.rs: CallNotes::locked`) |
| `*.heads.2027-q1.json` (RAMX, NANDX, BATX) | Open | The Solana Heads boards' buckets, weights, the quarter's channel mix and sentences, and Solana mainnet's Heads parameters, written by `from_heads_molds.py`. No sources: users post heads, back them with AMBA and fill them with bonded claims |

A board genesis makes up no money: USDC reaches the oracle list only through `OP_ORACLE_IN` (section 8).

The batch-forming service takes each new inbox once (`intake.rs: Intake::step`). A new value becomes a bonded
claim, `Commit` then `Reveal`, on the market's feed source (head 0) by the fetcher account, through the oracle's
rules unchanged (bond `BOND` = 10 units of the lists' cash). Otherwise the inbox becomes a `Poke`. The claim stands
after its challenge window like any other, and the source's value then moves the contract's index. Any account
with oracle cash may challenge it (section 7).

The market's index is the contract's live value: the board's base at listing (100 at 6 decimals), moved by the
source's change since then. On the production grid (terms `[0, 200000, 2000]`, `genesis.py: TERMS`) the index 100
is tick 500.

## 6. Imports and the ring

**The import request** (kind 7, `chain.cuh`) is 170 bytes: the 104-byte header (chain id, kind 7, market,
account 0, nonce 0, session 0, body length 64), a 64-byte row, and a zero signature length. It is unsigned.

| Body field | Meaning |
|---|---|
| op (byte 1) | 3 close, 4 settle, 5 oracle price, 7 credit line, 8 oracle payout, 9 house revenue |
| side (byte 2) | The value's source: 0 oracle, 1 stakers' fallback (settle only) |
| account (bytes 8..11) | The payee (op 8 only), else 0 |
| target (bytes 32..39) | n: the oracle position (ops 3, 4), a strictly increasing feed number (op 5), the pool's line number (op 7), `oracle_out` after the payout (op 8), `oracle_in` after the move (op 9) |
| reserved[0] (bytes 40..47) | The value: the settlement value, the index, the credit line, the payout amount, or the revenue |

**The ring** is per validator and not consensus state: 16 rows of 64 bytes (`RingRow`: market u32, op u8,
source u8, 2 zero bytes, n u64, value u64, 40 reserved bytes, the first 4 an op-8 payee). Only the host writes it;
only the card reads it. The validator's driver posts the rows its own service wrote (`oracle_ring.py`).

The service's ring file outlives a chain: after a re-anchor the new chain's service appends to the same file. A row
carries no chain id and n starts again on a new chain, so a new chain's row can equal a dead chain's byte for byte.
The service writes each row once per chain, not once per file: it compares a new row only with the rows from
`ring-from` on (the file's length when the chain's service first opened it, kept in that service's directory), so
the row is appended again and the card's ring holds it.

**The check** (`ring_check`), newest row first, for the import's (market, op, n):

| Ring holds | Result |
|---|---|
| The same row (value, source, account) | Admitted |
| No row for (market, op, n) | Withheld: no vote, not a refusal |
| A different row | Refused |

A replay of certified history applies recorded rows without reading the ring (`RING_RECORDED`). The leader places
an import only when its own ring holds the row. The batch former's service releases a close or settle import only
once the batch that produced it has been noted by validators of at least `import_weight` (a service configuration
parameter; `PipeGenesis.import_weight`), so that their rings already hold the row.

What each import does on the card:

| Op | Admitted when | Effect |
|---|---|---|
| 3 close | Market Open; form checks | Empties the book; market becomes Closed |
| 4 settle | Market not Final; source 0 or 1 | Pays every account in one pass on the value (`settle_pass`); market becomes Final |
| 5 oracle price | Market Open; n above the last mark (else `MARK_NOT_NEWER`, 17) | Sets the house market maker's reference mark |
| 7 credit | Credit build | Sets the house maker's credit line (outside this document) |
| 8 oracle payout | Section 8 | Pays a user out of the oracle |
| 9 house revenue | Section 8, "The house's revenue"; needs no ring row | Moves the house's revenue into the oracle |

**Oracle price rows** (op 5) carry the contract's live value: each component's change is the delegation-weighted
median over its live sources, combined as the contract's settlement would be (`contracts.rs: live_value`). It is a
reference for the house maker, never a settlement value. In production each service writes them from its own lists
(`--price-rows`), and the leader's service imports the newest while the source's newest print is recent enough
(`--price-max-age`).

## 7. Users' own oracle calls

**Production.** Any account of a market chain can make the calls any account could make on the Solana oracle.

1. **Encode.** The client builds a `UserRequest` (`user.rs`, borsh): version 1, the chain id, the market, the
   account, and one call. Its digest is `H("amoeba/tensor/oracle-user-request/v1" || bytes)` (domain without
   padding). Requests are at most 4,096 bytes. The gateway can encode from JSON (`user_json.rs`).
2. **Call note.** The user's own session signs four cancels at (`BID`, `CALL_PRICE + i`) with `CALL_PRICE` = 8,
   quantity 0, target = digest bytes `8i .. 8i+8`, at four fresh session nonces. The cards check them like any
   session request; a cancel of nothing changes no book.
3. **Submit.** The gateway checks that the pieces carry the request's digest from the request's account and one
   session, keeps the bytes by digest, and relays the pieces. It signs nothing and cannot change the call.
4. **Include.** Every service reads the committed pieces and assembles each call note per (account, session). The
   batch former takes the request whose bytes match the digest into its next batch as a submission signed by the
   account's list id and stamped `USER_STAMP | position` (`USER_STAMP` = 2^62, position = the note's last piece).
5. **Check.** A service notes a batch only if every submission that names a user account is backed by a call note of
   that account at that position whose digest is the call's, and the call is one users may make (`user::allowed`).
6. **Result.** The batch applies at every service; the call applies or the rules refuse it.

A user account's list id is `"L1AC" || account (u32) || 24 zero bytes`. Every other id in the lists is a SHA-256
output, so the two never collide.

Calls users may make: `Poke`, `Seal`, `Bounce`, `PostHead`, `Delegate`, `Undelegate`, `Sync`, `Expire`, `Commit`,
`Reveal`, `ChallengeClaim`, `ChallengeSource`, `FinalizeClaim`, `RefundCommit`, `FinalizeCase`, `SettleContract`,
`Fund`, `ClaimRewards`, `ClaimPrize`, `RollOverPrizes`, `CashOut`, the stakers' `Vote`, `VoteValue`, `OpenValueCase`,
`Propose`, and the staking list's `Stake`, `Unstake`, `Point`, `Settle`, `Collect`. Not allowed: `CashIn` (backed by
a deposit instead), `SetCouncil`, `InitBoard`, `SetBoardParams`, `SetItem`, `SetComponent`, `CreateQuarterPeriod`,
`ListContract`, `Rule`, `SetRulingDeadline`.

A batch former can delay a user's call. It cannot forge, alter or replay one: the call's bytes are bound by the
digest in the user's signed note, and a submission's id holds its position, so an id applies once. That holds as
long as the services' view of the chain is honest. They take users' call-note pieces and `OP_ORACLE_IN` deposits
from the gateway's feed without checking the users' signatures themselves (section 11).

## 8. Oracle cash

**Production** (`TC_ORACLE_CASH`, enabled in the production-credit profile). Users pay oracle bonds from their market
collateral, and get payouts back into it. The bridge's counters are not used, because Solana pays releases only in
order and a never-released withdraw would block the account.

**State.** Two per-market totals that only grow, in the market header after the credit line: `oracle_in` and
`oracle_out`. The oracle holds `oracle_in - oracle_out`. They are in the opening hash and carried across terms.

**Into the oracle: `OP_ORACLE_IN`** (cash op 11, `tc.cuh: do_cash`). A `CASH` request (kind 9) signed by the
account's root, amount in `reserved[0]`, no destination. Refused `COLLATERAL_SHORT` unless the amount is at most the
account's free collateral, and refused for the credit owner (the house maker's row holds borrowed cash). Effect:
`collateral -= amount`, `total_collateral -= amount`, `oracle_in += amount`.

Every service reads each applied `OP_ORACLE_IN`. The batch former adds `CashIn { amount }` for that account at that
position; followers note the batch only if a matching applied deposit backs it. The account's oracle cash grows.

**Back out: `OP_ORACLE_OUT`** (import op 8). A user's `CashOut { amount }` call takes the amount from the account's
oracle cash. The list keeps payouts in order; each gives a ring row (payee, n = the payouts' running total, amount)
that every service derives and the leader imports. The card admits it (`chain.cuh: oracle_out_reason`) only
if `amount > 0`, `n - amount == oracle_out` (exactly once, in order) and `n <= oracle_in` (never more out than in),
in any phase. Effect: `collateral += amount`, `total_collateral += amount`, `oracle_out = n`.

Conservation: a market's `total_collateral + oracle_in - oracle_out` changes only by bridge deposits and withdrawals.

### AMBA from the credit pool

Bridged AMBA and the carryover AMBA can back oracle sources. Both live in the credit
pool (`credit.rs`): bridged AMBA as an id's free AMBA, carryover stake as pool shares. As on Solana's Heads, AMBA
that backs heads is staked into the oracle itself, so it leaves the pool. Staked pool shares (the carryover's
included) back the house maker's credit; they reach the oracle only through the pool's own unstake (its timer) to
free AMBA, then as below.

**In: `oracle_in`** (pool log). The account's root signs it like every stake route (`credit_gateway.stake_message`,
action 7: its id, the amount, its signed-event count, the market and that market's oracle chain). The pool refuses it
beyond the id's free AMBA. Otherwise `free -= amount` and the (market, chain)'s `sent` total grows. The line names
the chain account it is for. The first move binds (market, chain, account) to the id; a move for that account by
another id is refused.

Every validator's oracle service replays the pool log itself (`credit::PoolFeed`, `tensor-oracle-svc --pool-log`)
and takes each `oracle_in` line of its market and chain that the pool applied. The batch former adds the account's
`FromPool { amount }`, stamped `USER_STAMP | POOL_STAMP | pool position`. A follower notes a batch only if each
`FromPool` in it matches such a line of its own replay (`CallNotes::backs`). A call note can never carry one. The
account's staking-list AMBA grows; from there it is staked, pointed, posted and delegated like any AMBA.

**Back out: `ToPool`** (a user's call, a call note). It takes AMBA that is not staked, never locked AMBA, and never
more in all than the pool sent this list (`pool_out <= pool_in`). The list keeps the payouts in order (account,
amount, n = the running total). The gateway appends the pool's `oracle_out` line once all four services show the same
payout. The pool admits it only if `n` is its last total for that (market, chain) plus the amount, `n <= sent`, and
the id is the one bound to the account. Effect: the id's free AMBA grows.

Conservation: the pool's `supply` (minted, plus carried and bridged in, less withdrawn, less `sent`, plus
`returned`) is the AMBA it holds; a list's AMBA is its genesis AMBA plus `pool_in - pool_out`.

**Limits.** The pool log is ordered by the gateway's test sequencer, and its signatures are checked by the gateway,
for these lines as for every pool line. The `oracle_out` line is the gateway's report of what all four services show;
the pool checks its order and bound, not the list itself. A market chain's lists start again on a new chain (a
re-anchored chain): AMBA in the old chain's list stays there, as oracle cash does.

### The house's revenue

**Production** (credit builds with oracle cash). As on Solana's Heads, the market maker's revenue on a market funds
that market's board. The card measures it from the market's own state (`settle/chain.cuh: house_revenue`, mirrored
in `traffic/oracle.py: Book.house_revenue`), only once the market is Final:

```text
revenue = max(0, row(credit owner) - credit_limit - max(0, received - sent))      0 after a short settlement
```

After the settlement has returned the credit line, the house holds no position or order, so its row is its cash;
`received - sent` is its net funding through the bridge. Losses sweep nothing, and a later profit first makes up an
earlier loss.

**The move: `OP_HOUSE_REVENUE`** (import op 9). Account = the credit owner, n = `oracle_in` after it, `reserved[0]` =
the amount. It needs no ring row and no signature: the card admits only exactly its own `house_revenue` amount, for
the credit owner, on a Final market, at the next n (`house_revenue_reason`: `BAD_ACCOUNT`, `BAD_QTY`, else
`ORACLE_OUT_ORDER`), so a sender can only make the protocol's own move, once. Effect: the house's row and the
market's total go down by the amount, and `oracle_in` becomes n. The gateway sends it (`house_revenue.py`) once its
replay shows the market Final with revenue.

**In the oracle.** The leader's service submits `HouseRevenue { product, amount }` for the house's account, stamped
with the import's position (`user.rs: revenue_submission`). Every service notes the batch only if that call is backed
by the applied import (same position, account and amount) and names the market's own board (`CallNotes::backs`); no
call note can carry one. Effect (`rewards.rs: house_revenue`): the house's oracle cash grows by the amount, then it
funds the board as a `Fund` would (the prize cut to the prize pool, the rest over the live delegations, or into the
board's reserve while none is live). On a locked board's market the call funds no board, so the revenue stays the
house's oracle cash there; the same holds when the board cannot take it, and on an AMBA board (below).

### AMBA boards

A board's money is USDC (oracle cash, above) or AMBA (`records::Currency`), fixed by its definition
(`"currency": "amba"`, applied as `SetBoardCurrency` at setup, before any money moves). On an AMBA board the bonds,
`Fund`, the delegators' rewards and the prizes are AMBA in atoms, and a user needs no USDC.

**In: `DepositOracle { amount }`** (a user's staking call). The signer's AMBA that is not staked, never locked AMBA,
goes to the oracle: the staking list's `oracle_sent` total for the signer grows. The oracle list admits what that total
shows beyond what it admitted at the signer's next call, so a deposit then a bonded call needs nothing between them.

**Back out: `WithdrawAmba { amount }`** (a user's oracle call) takes the account's AMBA in the oracle and grows its
`amba_returned` total; **`CollectOracle { account }`** (anyone's staking call) credits the account what that total shows
beyond what was credited, as AMBA not staked, never more in all than every account sent the oracle. On a locked
board's market both are backed, as a `CashOut` and a `ToPool` are.

Conservation: the oracle list's AMBA (accounts', custody, held) is what it admitted less what it returned; the staking
list counts what it sent less what it credited as one amount, so its total is its genesis AMBA plus the credit pool's
moves. AMBA in the oracle is not stake: it backs no source and votes in no case. Oracle cash is untouched: a
`HouseRevenue` on an AMBA board stays the house's cash.

## 9. Heads arithmetic

The `heads` crate is integer arithmetic with fixed rounding, shared with the Solana oracle program, so every
implementation agrees to the unit. It has no dependencies. The model uses it for:

| Function | Use |
|---|---|
| `median::weighted_median`, `median_u` | A contract's value across sources; the stakers' value cases |
| `channels` (incl. `distinct_origins`) | Each basket item's Spot, Contract and LTA components; thresholds count distinct origins |
| `liability`, `outcome`, `settle`, `rewards` | Bonds, slashes, awards, settlement of a contract |
| `thresholds::activates` | When a source counts |
| `time::quarter_start`, `contract_quarter` | The quarterly calendar |

One rule differs from Heads: the **settlement window is seven calendar days** before expiry
(`time.rs: SETTLEMENT_WINDOW_DAYS`, `settlement_window_start`), where Heads counts five UTC business days. They agree
when the expiry falls on a weekday at midnight.

## 10. Settlement inputs

A market is bound to its oracle period (product, expiry) and to its card terms (`lo_value`, `value_per_tick`,
`k`). Its first term takes the terms from the genesis tool (`genesis.py: TERMS`); later terms carry them. `k` must
equal the card's compiled `CO_K`.

| Row | When the service emits it | Value | Source |
|---|---|---|---|
| Close (op 3) | At the first oracle position whose time is at or after expiry | 0 | 0 |
| Settle (op 4) | At the first oracle position where the period is Settled (the weighted median over the 7-day window) or a stakers' value case decided a value | That value | 0 oracle, 1 stakers' fallback |

At most one close and one settle a market. The settlement per lot is computed on the card from the value and the
terms; `settle.rs` (model crate) states the same rulebook and `vectors/settlement-v1.txt` holds known answers.

## 11. Trust and limits

- **The oracle runs on validators' CPUs.** A card trusts its own validator's service for the rows in its ring. If
  services disagree, imports are withheld or refused; if a quorum of services is wrong in the same way, the card
  executes their rows.
- **The batch former** chooses order and timing within the tolerance, and is trusted for events of identities that
  are not user accounts (section 4). It is a single fixed service today.
- **The gateway is trusted for what the chain applied.** Services check validators' note signatures themselves.
  They do not check users' signatures. They take users' call-note pieces and applied `OP_ORACLE_IN` deposits,
  with their committed positions, from the gateway's feed, and AMBA moved in from the credit pool from the pool log
  the gateway sequences. A dishonest gateway could therefore forge a user's
  call or an oracle-cash deposit, not just stall or skew acceptance. Each service reading its own validator's
  committed archive, or checking user signatures itself, is not built.
- **The index** is whatever the reporter's sources say. The challenge rules are the defense against a wrong claim.
- **Not built:** validators as staking targets; leader rotation for the oracle; a
  validator-owned clock; a reveal window in seconds (the reveal window counts oracle-list positions, marked `OPEN:`
  in `claims.rs`); boards proposed by users (a proposal carrying a whole definition, and a market chain opened for
  it); moving a settled quarter's house revenue to the next quarter's board, which is another market chain (until
  then it stays the house's oracle cash on the settled chain).
