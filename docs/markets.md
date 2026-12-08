# Market rules

This document gives the rules an Amoeba L1 market applies to the requests it executes: the order book, matching,
collateral and solvency, settlement on the oracle value, and the credit line that backs the house maker. All
arithmetic is exact integer arithmetic. Request formats are in [transactions.md](transactions.md). How the
resulting state is committed is in [state-commitments.md](state-commitments.md).

The production code is the source of truth. The reference for the rules is the scalar device code in `tc.cuh`
(matching, collateral, cash) and `settle/settle.cuh`, `settle/chain.cuh`, `settle/chain_auth.cuh` (settlement,
imports, credit). Production executes ranges with a parallel engine (`engine/lanes.cuh`, `engine/contested.cuh` and
related files), whose results are defined to be the scalar rules' (see [Execution order](#execution-order)).

## Status

| Feature | Status |
|---|---|
| Central limit order book, 1,024 ticks, FIFO at each tick | Implemented, production |
| Limit and cancel | Implemented, production |
| Funded trading: collateral, admission check, withdrawals | Implemented, production |
| Deposits by validator attestation (bridge, request kind 12) | Implemented, production |
| Chunked price-level commitments | Implemented, production (commitment only; no effect on matching) |
| Settlement on an imported oracle value (close, settle, council source) | Implemented, production |
| Oracle mark import (`OP_ORACLE_PRICE`) used by the house-maker guard | Implemented, production |
| House-maker quotes (worm sections, post-only) | Implemented, production |
| Credit line backed by staked AMBA | Production-credit profile only (`TC_CREDIT=1`) |
| Oracle cash (collateral into the oracle and back) | Production-credit profile only (`TC_ORACLE_CASH=1`) |
| Capped ranges (orders with their own lo and hi) | Absent: every order is a claim on the whole grid |
| AMBA/USDC spot market | Absent: designed only, nothing built |
| Maker slots | Absent from production builds |
| Fees, funding payments, liquidations, margin calls | Absent by design |

## Units and constants

| Name | Value | Meaning | Source |
|---|---:|---|---|
| `TICKS` | 1,024 | Price levels per side; a price is a tick `p` in 0..1023 | `tc.cuh` |
| `T` (`CO_TOP`) | 1,023 | Top tick | `tc.cuh` |
| `k` (`CO_K`) | 2,000 | Cash units per tick per lot | `tc.cuh` |
| `ORDERS` | 4,096 | Resting-order slots per market, shared by all accounts | `tc.cuh`, production build |
| `ACCOUNTS` | 131,072 | Account rows per market | production build |
| `R` | 100,000 | Account slots that can sign requests | production build |
| `CO_TOTAL_MAX` | 2^62 | Bound on a market's total collateral | `tc.cuh` |

**Cash unit.** Collateral is counted in cash units. Collateral enters through the bridge, which credits one unit for
each base unit locked on Solana. Markets hold USDC, so one cash unit is 10^-6 USDC (`service/bridge.py`).

**Lot.** One lot of a market is one capped claim on the whole grid. Bought at tick `p`, it costs `k * p` cash units.
At settlement it pays `s` cash units, with `0 <= s <= T * k`. A short is the other side of the same claim.

**Terms.** Each market has terms `[lo_value, value_per_tick, k]` that map an oracle value onto ticks
(`settle/settle.cuh: Terms`). Collateral builds require `k == CO_K` (`settle/chain.cuh: terms_valid`). A chain's
first term takes the service's default `[0, 200000, 2000]` (`genesis.py: TERMS`). With 6 value decimals, tick `p`
then stands for the index value `0.2 p`, and one lot moves $0.01 per index point. Later terms carry their chain's
terms unchanged. The terms are a genesis input to the card. They are not hashed into the state root or the genesis
id. Each validator receives them at term start (`core_b_live_sink.cu`, the opening's economics words). A Final
market's root binds the `k`, `value` and `s` it settled with.

## Market state

Per account: `net_lots` (i64; positive is long), `collateral` (i64, at least 0), `sent` and `received` (u64 totals
moved out through withdrawals and in through deposits). Per market: the book, `executed` (the last position used),
`live` (resting orders), `total_collateral`, the settlement record, and in credit builds the credit line and the
oracle totals. Not committed, and rebuilt from the book when needed: per account, the resting sums
`B` (bid lots), `b` (sum of `p * lots` over its bids), `A` (ask lots) and `a` (sum over its asks)
(`tc.cuh: CoAgg, co_rebuild`).

## Execution order

Each market is one sequence. Ranges execute in anchor order, and requests within a range in arrival order
(`core_b_exec.cuh`). For each request:

1. **Admission** (`auth.cuh: apply_with`) checks form, chain id, market, account, signature, nonce and retry. A
   refused request is taken out of the range and the range is walked again without it. It takes no position and
   changes nothing ([transactions.md](transactions.md#admission-and-outcome)).
2. **Application.** An admitted request takes the next position (`executed += 1`) and runs the rules below. If a
   rule refuses it, the outcome has status 1 (rejected) and a reason, and nothing else changes. It still takes its
   position and uses its nonce.

The parallel engine (`TC_ENGINE=1`, with `TC_CO_CONTESTED`, `TC_CO_PREFIX_SCAN`, `TC_CO_MARGIN_BOUND` and
`TC_CO_SERIAL_MARGIN_BOUND` in production builds) must give exactly the result of applying `tc.cuh: apply_event`
to each event in position order: the same fills, outcomes, leaves and roots. The repository's engine-equivalence
fixtures (for example `engine_equivalence.cu`) compare full market images, event leaves and roots against the
scalar device matcher. The gateway also
replays every applied request with an independent book (`traffic/oracle.py`) and reports any mismatch.

## Validation and reasons

`tc.cuh: validate` checks a row in this order. The first failure is the outcome's reason:

| Reason | Code | When |
|---|---:|---|
| `BAD_VERSION` | 1 | `version != 0` |
| `BAD_FORMAT` | 2 | `flags` or `pad` not zero; a reserved word set where not allowed; a cash op with `side`, `price`, `qty` or `target` set |
| `BAD_MARKET` | 3 | Row market is not this market |
| `UNKNOWN_OP` | 4 | Op not allowed; also a test-faucet deposit in a build without the faucet |
| `BAD_ACCOUNT` | 5 | `account >= ACCOUNTS`; a credit import with no credit owner |
| `BAD_SIDE` | 6 | `side > 1` |
| `BAD_PRICE` | 7 | `price >= 1024` |
| `BAD_QTY` | 8 | A limit with `qty == 0`; a withdraw or oracle transfer of 0 |
| `NOT_FOUND` | 9 | Cancel: no resting order with that position at that side and price |
| `NOT_OWNER` | 10 | Cancel: the order belongs to another account |
| `REMAINDER_DROPPED` | 11 | Status accepted: the order filled what crossed, and no slot was free for the rest |
| `ARITHMETIC_OVERFLOW` | 12 | The taker's after-state would leave i64 |
| `MARKET_CLOSED` | 14 | A trade, cancel, deposit (either kind) or oracle-in after close; an import in a phase that forbids it |
| `COLLATERAL_SHORT` | 15 | Free collateral would go negative; a total past `CO_TOTAL_MAX` |
| `CREDIT_OWNER` | 16 | The credit owner's limit order while its line is open (credit builds) |
| `MARK_NOT_NEWER` | 17 | An oracle price import not newer than the current mark |
| `ORACLE_OUT_ORDER` | 18 | An oracle payout that is not exactly the next one (oracle-cash builds) |

Code 13 (`SLOT_QUOTE`) belongs to maker slots and does not occur in production. The request parser already refuses
most format errors before execution (`MALFORMED`, no position). The reasons above are what remain for admitted rows.

## The order book

Each side has 1,024 levels. Each level is a FIFO of resting orders `(position, account, remaining)`. An order's id is
the position of the request that placed it. All of a market's resting orders share `ORDERS` slots. The book never
rests crossed: every resting bid is below every resting ask.

### Limit order

A limit `(side, price p, qty q)` from account `t` (`tc.cuh: do_limit`):

1. **Funding check first** (`co_admits`), described in [Admission check](#admission-check). If it fails, the order is
   rejected whole: no fill, nothing rests.
2. **Walk.** While `q` remains and the best opposite level crosses `p` (an ask at most `p` for a buy, a bid at least
   `p` for a sell), take the head of that level's FIFO. `take = min(remaining, maker.remaining)`.
3. **Fill.** Each fill is at the maker's tick `m` and records `(maker position, maker account, m, take)`. For a buy,
   the taker gains `take` lots and pays `k * take * m` collateral to the maker. For a sell the directions reverse.
   `fills += 1`, `filled += take`, `notional += take * m` (in tick-lots, not cash units).
4. **Self-trade.** If the maker is the taker, the fill is recorded and the maker order is consumed, but no balance
   changes. Self-trades are allowed.
5. A maker order filled to zero leaves the book. An emptied level moves the best price to the next non-empty level.
6. **Remainder.** If quantity remains and a slot is free, it rests at `p` at the tail of the FIFO with
   `position = this request's position`, and `rested` reports it. If no slot is free, it is dropped: status accepted,
   reason `REMAINDER_DROPPED`.

There is no fee, no minimum size, no price band and no rate limit in the rules.

### Cancel

A cancel names `side`, `price` and `target` (the order's position) (`tc.cuh: do_cancel`). The level at
`(side, price)` is searched for `target`. If absent, `NOT_FOUND`. If owned by another account, `NOT_OWNER`.
Otherwise the order leaves the book and `rested` reports its remaining lots. A cancel never moves collateral. It
only releases the order's reservation.

## Collateral and solvency

### Free collateral

For an account with position `n`, collateral `C` and resting sums `B, b, A, a` (`tc.cuh: co_free`, in signed 128-bit):

```text
short   = max(0, -n)
long    = max(0,  n)
lock    = T * short
bid_gain = T * min(B, short) - b
ask_gain = a - T * max(0, A - long)
reserve = max(0, -bid_gain, -ask_gain)
free    = C - k * (lock + reserve)
```

`lock` is what a short position holds: the whole claim, `T` ticks per lot. A long has paid its price and holds
nothing more. `reserve` is the exact worst further loss if any subset of the account's resting orders fills at its own
prices. Because the book is never crossed, the worst case is one-sided: all bids or all asks.

An equivalent two-endpoint form is used by the engine's fast path. It holds whenever the account's bids are below
its asks, which the book guarantees:

```text
free = min( C - k * b,  C + k * (T*n - T*A + a) )
```

The first term is the payout floor if every bid fills and the settlement value is 0. The second is the floor if
every ask fills and the value is the top.

### Invariants

Every committed state satisfies (`tc.cuh: co_invariants`):

- **I1** `free >= 0` for every account.
- **I2** `collateral >= 0` for every account, and the rows' collateral sums to `total_collateral`.
- `sum(net_lots) == 0` over the market.

A fill against an account's resting order, a cancel, a self-trade and a close never lower that account's `free`.
Only its own new order and its own withdrawal can, and both are checked.

### Admission check

`co_admits` walks the same price-time path as the match without changing anything. It computes the taker's
after-state:

- `n' = n + Δlots`, `C' = C - Σ k * take * m` (non-self fills only).
- Self fills remove the matched lots from the taker's own resting sums.
- A remainder that will rest (a slot will be free after the fills) is added to the resting sums at `p`.

If `n'` or `C'` falls outside i64 the reason is `ARITHMETIC_OVERFLOW`. If `free(after) < 0` it is
`COLLATERAL_SHORT`. Makers need no check. Under I1, a fill at a maker's own resting price cannot lower the maker's
free collateral.

The engine's margin-bound fast path (`TC_CO_MARGIN_BOUND`) admits a whole segment when, per account, the sum of its
orders' worst debits fits both opening endpoints. The debit of a bid `(p, q)` is at most `k*p*q` against the first
endpoint, and of an ask at most `k*(T-p)*q` against the second. When the bound fails, the ordered check above
decides. The bound is designed to admit only segments in which every order would also pass the ordered check, and
the repository's model checks and engine fixtures compare the two.

### Withdraw

`CASH` with `OP_WITHDRAW` and amount `x = reserved[0]` (`tc.cuh: do_cash`): `x == 0` is `BAD_QTY`. If `x > free` it is
`COLLATERAL_SHORT`. Otherwise `collateral -= x`, `sent += x`, `total_collateral -= x`, and `notional = x`. A withdraw is
accepted in every phase, including after settlement. The credit rules below change the bound for the credit owner
and after a short settlement. Releasing the funds on Solana is the bridge's job ([bridge.md](bridge.md)).

### Deposit

A bridge deposit (request kind 12) carries an account's total deposited on Solana, attested by a quorum of
validators. It executes as `OP_BRIDGE_IN` (`tc.cuh: do_cash`; `bridge_chain.cuh`):

```text
credit = max(0, total - received)
received = max(received, total)
collateral += credit, total_collateral += credit
```

A total that would take `total_collateral` past `CO_TOTAL_MAX` is `COLLATERAL_SHORT`. An attestation whose total is
not above `received` is refused `ALREADY_EXECUTED` at admission, so a repeated attestation never credits twice.
`OP_DEPOSIT` in a `CASH` body credits only in test-faucet builds. In production it is `UNKNOWN_OP`. How validators
observe deposits is in [bridge.md](bridge.md).

## Settlement

Settlement values come from the oracle service, which runs beside each validator on the CPU. They enter a market
as **imports**: unsigned 170-byte requests of kind 7 whose body is a transaction row
(`settle/chain.cuh: parse_import, import_request`). Each validator's host writes the rows its oracle service has
checked into a local ring (`settle/chain.cuh: Ring`, 16 rows). An import is admitted only if the validator's own ring
holds the same row (`ring_check`). With no such row it waits (no vote). With a different row under the same
`(market, op, n)` it is refused. A replay of recorded history applies recorded rows as they are.

| Op | Row fields | Allowed phases | Effect |
|---|---|---|---|
| `OP_CLOSE` (3) | `target = n` | Open | Empty the book; phase Closed; record `n` |
| `OP_SETTLE` (4) | `target = n`, `reserved[0] = value`, `side = source` (0 oracle, 1 council) | Open or Closed | Empty the book; pay out at `s`; phase Final |
| `OP_ORACLE_PRICE` (5) | `target = n`, `reserved[0] = value` | Open | Set the oracle mark (house-maker guard reference) |
| `OP_CREDIT` (7) | `target = n`, `reserved[0] = L*` | Open or Closed | Move the credit line (credit builds) |
| `OP_ORACLE_OUT` (8) | `account` payee, `target = n`, `reserved[0]` amount | Any | Pay out of the oracle (oracle-cash builds) |

Every other field of an import row must be zero (`BAD_FORMAT`). An import ends its range.

**Emptying the book.** All resting orders are removed, and with them all reservations. For a close or settle, the
outcome reports `rested` = the number of orders removed and `notional` = their lots (`chain.cuh: empty_book_scalar`).

**Per-lot settlement value** (`settle/settle.cuh: per_lot`), with the product in 128 bits and an explicit
128-by-64-bit long division:

```text
s = 0                                                          if value <= lo_value
s = min( floor((value - lo_value) * k / value_per_tick),  T * k )   otherwise
```

**Payout** (`settle/settle.cuh: co_payout`; `settle/chain.cuh: settle_scalar`), for every account row:

```text
collateral = collateral + net_lots * s       (exact; fits i64 for every admitted state)
net_lots   = 0
```

The record becomes `{phase Final, source, n, value, k, s}`. The only rounding is the floor in `s`, one number shared
by every account. Because `sum(net_lots) == 0`, the payouts sum to `total_collateral` exactly. With I1, every payout is
at least 0.

**After close.** In Closed or Final, a trade, cancel, deposit (`CASH` or bridge) or oracle-in is rejected with its own validation
reason, or `MARKET_CLOSED` if it would otherwise pass. It still takes its position. A withdraw still executes. A
second close, or a settle after Final, is `MARKET_CLOSED`.

**Oracle mark.** `OP_ORACLE_PRICE` sets the worm table's mark to
`tick = min(floor((value - lo_value) / value_per_tick), 1023)` (0 at or below `lo_value`), with its oracle position
`n`. Only a strictly newer `n` replaces the mark. An older one is `MARK_NOT_NEWER` (`settle/chain_auth.cuh:
apply_import`). The mark is the house-maker guard's reference price. It does not affect matching or settlement.

How the oracle service forms `value` (the settlement window, sources, challenges and the council fallback) is not
part of the market rules. It is described in [oracle.md](oracle.md).

## House-maker quotes

The house maker's quotes reach the book as worm events (`worm/worm.cuh`, `worm/worm_auth.cuh`): a `WORM` section
signed by a validator hot key, then one `WORM_PLACE` event per quote, all placed by the leader. Each quote that
passes rests as an **ordinary order** of the slot's owner account. Its id is its own position, and it matches by the
same FIFO rules as any order. A quote is placed only if all of these hold:

- it does not cross the opposite best price (post-only);
- a book slot is free;
- the owner's free collateral stays non-negative with the quote added;
- in credit builds, while the owner borrows, the carry rule below holds.

Otherwise the quote is omitted (status 5) and nothing rests. Worm event statuses are 4 placed, 5 omitted, 6 planned,
7 unchanged and 8 withdrawn. The guard's parameters (levels, band around the mark, size, position limit, age) and the
section format are in [worm.md](worm.md).

## Credit

Production-credit builds only (`TC_CREDIT=1`). Staked AMBA, held in an off-chain pool, backs a credit line that lets
one account, the market's **credit owner** (the house maker), quote beyond its own cash. On the card the line is
four committed words: `credit_owner` (u32, `0xFFFFFFFF` for none), `credit_limit` (`L`), `short_d` (`D`), `short_r`
(`R`) (`tc.cuh: MarketState`; `settle/chain.cuh`).

**The line lives in the owner's row.** The owner's `collateral` holds its own cash plus `L`, so every funding check
reads the line with no special case. `total_collateral` includes `L`, and the market's real custody is
`total_collateral - L`.

**Moving the line** (`OP_CREDIT`, target `L*` computed by the pool's services and admitted through the ring like
any import) (`credit_target`, `credit_apply`):

```text
f  = free(owner)                       (row - k * (lock + reserve))
L' = max(L*, L - f)                    (never below what the owner's position and quotes could cost)
owner.collateral += L' - L;  total_collateral += L' - L;  credit_limit = L'
```

There must be a credit owner, or the reason is `BAD_ACCOUNT`. `L'`, and the total after the move, must not exceed
`CO_TOTAL_MAX`, or the reason is `COLLATERAL_SHORT`. The outcome's `notional` is `L'`.

**While the line is open** (`credit_limit > 0`):

- The owner's limit orders are rejected with `CREDIT_OWNER`. Its cancels and cash requests pass. It quotes only
  through worm sections.
- Each worm quote must also pass the **carry rule** (`worm_auth.cuh: worm_carry_ok`). With `C = row - L` its own
  cash, every possible fill of its resting orders must keep `C + k*T*max(0, n) >= 0`. The check takes the worst
  one-sided fill: for the section's quotes exactly, in fill priority order, and for the owner's other resting
  orders in full.
- The owner may withdraw at most `free - L` (`tc.cuh: credit_withdraw`).

Whether or not the line is open, the credit owner cannot move collateral into the oracle (`CREDIT_OWNER`).

**Settlement with credit** (`settle/chain.cuh: credit_settle`, after the payout pass). Let `P` be the owner's payout:

```text
real = P - L
if real >= 0:  owner.collateral = real;  total_collateral -= L;  D = R = 0
else:          owner.collateral = 0;  D = -real;  R = total_collateral - P;  total_collateral = R
credit_limit = 0
```

`D` is the shortfall, which the outcome reports with its low 32 bits in `fills` and high 32 bits in `filled`. `R` is
everyone else's payouts.

**Withdrawals after a short settlement** (`D > 0`). Everyone else's rows sum to `R`, but custody holds only `R - D`.
A withdraw of `x` debits the row by `debit = ceil(x * R / (R - D))`, which must not exceed the row's free collateral,
and releases `x`. The difference `debit - x` is reported in the outcome (low 32 bits in `fills`, high in `filled`) and
is paid to the user in AMBA by the staking pool, off-chain. If `R <= D`, every withdraw is `COLLATERAL_SHORT`.

## Oracle cash

Production-credit builds only (`TC_ORACLE_CASH=1`). Users can move collateral into the oracle, for example to bond
an oracle call, and the oracle pays it back. The market commits two totals, `oracle_in` and `oracle_out`
(`oracle_out <= oracle_in`).

- **In:** `CASH` with `OP_ORACLE_IN`, root-signed, amount `x > 0`, Open phase only. It requires `x <= free`, and the
  credit owner may not use it. Then `collateral -= x`, `total_collateral -= x`, `oracle_in += x`. `sent` and
  `received` are untouched; they remain the bridge's counters.
- **Out:** import `OP_ORACLE_OUT` to payee `a`, amount `x > 0`, `target = n`. It must be exactly the next payout,
  `n - x == oracle_out`, and never more than ever came in, `n <= oracle_in`, or the reason is `ORACLE_OUT_ORDER`. Then
  `collateral[a] += x`, `total_collateral += x`, `oracle_out = n`. Payouts are allowed in every phase.

## Arithmetic rules

- No floating point anywhere in the rules.
- Prices are u32 ticks below 1,024. Quantities are u32 lots.
- Rows are i64 (`net_lots`, `collateral`) and u64 (`sent`, `received`). Free collateral, admission after-states,
  the credit target and payouts are computed in signed 128 bits, then range-checked before any write.
- Settlement uses an explicit 128-bit product and a bit-by-bit 128-by-64 division (`settle/settle.cuh: mul64,
  div128`). The credit debit's ceiling division is written the same way (`tc.cuh: credit_div`). Nothing relies on a
  compiler's 128-bit division.
- `notional` in a trade outcome is `Σ take * price` in tick-lots. Cash moved is `k` times that, summed over non-self
  fills.

## Not in production

- **Capped ranges.** An order has no `lo` or `hi` of its own. Every lot is a claim on ticks 0..1023, and the API shows
  it as `lo 0, hi 1023`. Ranged orders, and the leverage they would give, need a change to the transaction row and
  the rules.
- **AMBA spot market.** A separate AMBA/USDC market with two-balance rows was designed. Nothing is built, and no such
  market exists.
- **Maker slots.** An earlier design for staked maker models with slot quotes (`slots/bank.cuh`, reason 13,
  request kinds 4 to 6, `auth-state/*s` roots) is compiled out. The house maker uses worm sections instead.
- **Fees and funding.** None. Every unit deposited can be withdrawn, and settlement pays the market's total
  collateral exactly.
