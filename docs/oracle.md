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
  ring.

So agreement on the oracle comes from the market chain's consensus (the notes) plus determinism (every service
applies the same batches in the same order and derives the same rows). A service that diverges writes different
rows, and its card then refuses the leader's import.

| Part | Code |
|---|---|
| Both lists and their rules | model crate (`tensor-model`): modules `oracle`, `stake`, `lists`, `service` |
| Notes, batch acceptance, ring rows | `pipe.rs` (`Pipe`) |
| Users' calls | `user.rs`, `user_json.rs` |
| Index intake | `intake.rs` |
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

**Money in the lists is not yet real.** AMBA in the staking list and cash in the oracle list are counters set by
the lists' genesis. The one exception is oracle cash moved in from a market (section 8). Staking real AMBA in the
oracle is **designed** only.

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
or fixed values. **The production profile's default is fixed values** (RAMX and NANDX at 100), each read a fresh
print stamped by the leader's clock.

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
| op (byte 1) | 3 close, 4 settle, 5 oracle price, 7 credit line, 8 oracle payout |
| side (byte 2) | The value's source: 0 oracle, 1 stakers' fallback (settle only) |
| account (bytes 8..11) | The payee (op 8 only), else 0 |
| target (bytes 32..39) | n: the oracle position (ops 3, 4), a strictly increasing feed number (op 5), the pool's line number (op 7), `oracle_out` after the payout (op 8) |
| reserved[0] (bytes 40..47) | The value: the settlement value, the index, the credit line, or the payout amount |

**The ring** is per validator and not consensus state: 16 rows of 64 bytes (`RingRow`: market u32, op u8,
source u8, 2 zero bytes, n u64, value u64, 40 reserved bytes, the first 4 an op-8 payee). Only the host writes it;
only the card reads it. The validator's driver posts the rows its own service wrote (`oracle_ring.py`).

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
  with their committed positions, from the gateway's feed. A dishonest gateway could therefore forge a user's
  call or an oracle-cash deposit, not just stall or skew acceptance. Each service reading its own validator's
  committed archive, or checking user signatures itself, is not built.
- **The index** is whatever the reporter's source says; in production it is a fixed value. The challenge rules are
  the defense against a wrong claim.
- **Not built:** real AMBA in the staking list; validators as staking targets; leader rotation for the oracle; a
  validator-owned clock; a reveal window in seconds (the reveal window counts oracle-list positions, marked `OPEN:`
  in `claims.rs`).
