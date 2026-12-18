# The bridge between the L1 and Solana

USDC and AMBA stay on Solana. The Amoeba L1 holds counters that a Solana vault backs one to one: a unit of cash on
the L1 is a claim on one base unit of USDC (10^-6 USDC) locked in the bridge program's vault, and a unit of bridged
AMBA a claim on one base unit of AMBA (10^-9 AMBA). This document describes the protocol: deposits, withdrawals and
releases, the validators' attestations, what the Solana programs check, the two programs, what is deployed, who can
sign a release today, how AMBA uses the same machinery (section 7), and how USDC moves between markets without
leaving the L1 (section 8).

Production code is the reference. Symbols are cited as `file: symbol`. All integers are little-endian. `H` is
SHA-256. `pad32("text")` is the text zero-padded to 32 bytes.

## 1. The model

Both directions are differences of monotone counters. Nothing pays twice, because a repeated, late or replayed
message moves a counter by nothing.

| Where | Counter | Meaning | Only grows |
|---|---|---|---|
| Solana `Ledger[mint][recipient]` | `deposited` | Every unit ever deposited for this L1 account | yes |
| Solana `Ledger[mint][recipient]` | `released` | Every unit ever paid out for it | yes |
| L1 market account | `received` | The largest `deposited` total the market has credited | yes |
| L1 market account | `sent` | Every unit the account ever withdrew to Solana | yes |

Bridged AMBA keeps the same two L1 counters, `received` and `sent`, where it lands (section 7).

Cash is per market: each market is its own chain, with its own accounts. The Solana recipient names the chain, so
one deposit is credited to one market only:

```
recipient = H("amoeba/bridge/recipient/v2" || chain id (32) || the account's Falcon root public key (897))
```

The domain is the 26 ASCII bytes without padding (`core_b_bridge_sink.cuh: recipient_of`,
`bridge_validators.py: recipient`). The chain id is term 1's genesis id of the market chain. The root key is the
account's first key (its genesis root, or the key its `OPEN` installed). A later `ROOT_CHANGE` does not move the
recipient: it is carried across terms in the opening (`bridge_recipient_of`, `carried_bridge_recipients`). Between
futures markets of one transfer registry, USDC moves by a shared-USDC transfer, with nothing on Solana (section 8).
To move money into or out of any other market, withdraw from one and deposit into the other.

The invariant, per mint:

```
vault balance = sum over ledgers (deposited - released)
L1 side      = sum over markets (total_collateral + oracle_in - oracle_out)
               + withdrawals committed on the L1 and not yet released on Solana
               + transfers debited on one market and not yet credited on another (section 8)
```

For USDC the spot market counts its `total_quote` in place of `total_collateral`; AMBA's side is in section 7. A
market's total changes only by deposits, withdrawals and transfers (fills move collateral between accounts,
settlement pays exactly what claims hold, and oracle cash is accounted separately). The service exposes both sides
(`GET /v1/l1/backing`).

## 2. Deposits (Solana to L1)

1. **On Solana.** The user's wallet calls `Deposit { recipient, amount }`. The program transfers into the vault with
   `transfer_checked` and adds **what arrived** to `ledger.deposited` and the mint's `deposited_total` (for a
   Token-2022 mint with a transfer fee, the fee is not counted). Anyone may deposit for any recipient.
2. **Observation.** Each validator's host reads the program's `Ledger` accounts of the market's collateral mint from
   its own Solana RPC endpoint, at `finalized` commitment (`bridge_validators.py: Observer`), and posts each account's
   first 82 bytes (`kind, bump, mint, recipient, deposited, released`) to its card through the bridge board. An
   observer never falls back to another endpoint: if its source fails, it does not attest that round. On mainnet
   the service refuses to start unless the four sources (`--bridge-sources`) are https endpoints of four different
   providers (registrable domains; no IP address or forwarder), and each observer posts a grown Ledger only when a
   second provider's source (the next one in the ring) returns the same 82 bytes.
3. **Check on the card.** The execution sink (`core_b_bridge_sink.cuh: observe`) copies the job off the host page,
   then checks: the bytes are a ledger (kind 3, 82 bytes); its mint is the configured mint; its recipient is this
   account's recipient (the account must have a root key); `deposited` is above the account's committed `received`.
   It then writes the observation message into device memory:

   ```
   pad32("amoeba/bridge/deposit/v1") || chain id (32) || market (u32) || account (u32) || observed total (u64)   (80 bytes)
   ```

   The ordering module signs it with the term's **hot key** (purpose receipts; see `keys-and-identity.md`).
4. **Certificate.** Any relayer joins the observations of at least 3 validators into one `BRIDGE DEPOSIT` request
   (kind 12, `bridge_chain.cuh`):

   | Part | Content |
   |---|---|
   | Header (104) | auth domain, chain id, kind 12, market, account; reserved, nonce, session zero; body length 64 |
   | Body (64) | The total (u64), the key hash (32; all zero except in an opening deposit, below), then 24 zero bytes |
   | Signatures | u16 length, then 3 to N entries of 73 bytes, signers strictly increasing: signer (u8), its observed total (u64, at least the body's total), Ed25519 signature (64) over its own observation |

   The credited total is the request's total, which a relayer sets to the smallest observed total, since every
   signer's total must be at least it.
5. **Execution.** Every card checks the request (`deposit_refusal`): form (`MALFORMED`, 2, including fewer than 3
   entries), chain id (`WRONG_GENESIS`), market, account, each signature by a granted validator with the receipts
   purpose against the **genesis hot keys of the running term** (`BAD_SIGNATURE`, 6), and finally that the total is
   above `received` (`ALREADY_EXECUTED`, 14). Refusals take no position. Applied, it is one stream position and an
   `OP_BRIDGE_IN` cash event that credits `total - received` and sets `received = total` (`tc.cuh: do_cash`). The
   request id covers the header and body, not the signatures, so two certificates for the same total are one
   deposit.

A certificate is valid only in the term whose hot keys signed it; `received` carries across terms, so a replay in
a later term credits nothing. The deposit request uses no account nonce.

### Opening deposits

A keyless slot opens only once a deposit funded it (`keys-and-identity.md`, section 4.2). Its first deposit is an
**opening deposit**: the user sends the two `KEY` parts of the key for the slot, then deposits to that key's
recipient (the recipient depends only on the chain id and the key, not on the slot).

- **Observation.** Each validator's host also reads from its own card every key waiting in a keyless slot (both
  `KEY` parts pending: `tc_live_sink_bridge_pending`) and names the slot by that key's recipient
  (`bridge_validators.py: Recipients.set_pending`). A recipient a keyed slot already names is not taken, and of
  several keyless slots waiting with one key the earliest pair is. The job is the ledger's 82 bytes followed by the
  key hash. The sink checks that the slot has no key, that both parts of that key are pending for it in the committed
  state, that the slot is bound to no other key, and that the ledger's recipient is that key's
  (`core_b_bridge_sink.cuh: opening_recipient`). The message is
  ```
  pad32("amoeba/bridge/deposit-key/v1") || chain id (32) || market (u32) || account (u32) || observed total (u64)
  || key hash (32)                                                                                          (112 bytes)
  ```
- **Certificate.** As above, with the key hash in body bytes 8..40. Every signature is over the 112-byte message,
  so a relayer cannot name another key.
- **Execution.** After the signatures, the card refuses it `ACCOUNT_TAKEN` (17) when the slot has a key or is bound
  to another key. Applied, it credits the slot as any deposit and binds it to the key (`bridge_chain.cuh`). That
  key's `OPEN` then installs it, and from then on the slot's deposits take the keyed form above.

## 3. Withdrawals and releases (L1 to Solana)

### 3.1 The withdraw on the L1

The account's root signs a `CASH` request (kind 9) with op `OP_WITHDRAW` (9), the amount in `reserved[0]`, and in
`reserved[1..2]` the first 16 bytes of

```
H("amoeba/withdraw-destination/v1" || destination token account (32))
```

(`auth_wire.cuh: parse`; domain without padding). At execution the market checks the amount against the account's
free collateral, then `collateral -= amount`, `sent += amount`. A withdraw with a zero destination commitment
authorizes no release.

A withdraw's receipt (root-signed, `CASH`) keeps its op in the receipt's `session` word (`auth.cuh:
root_receipt_word`; 0 for every other root receipt). Oracle cash (`OP_ORACLE_IN`) has a withdraw's outcome (accepted,
notional = amount) but does not raise `sent`; the sink tells them apart by this word only. On the spot market the
word is `op | side << 8`, so it also names the withdraw's asset (section 7). The word is not committed: no event
leaf, receipt leaf, state root or export reads it, and retries match a root receipt without it.

### 3.2 Withdraw facts

As it commits, each validator's sink writes a **withdraw fact** for every applied withdraw
(`core_b_bridge_sink.cuh: write_facts`, `core_b_bridge_facts.cuh: scan`), 128 bytes:

```
pad32("amoeba/bridge/withdraw-fact/v1") || chain id (32) || market (u32) || account (u32) || request id (32)
|| amount (u64) || outbound total after (u64) || position (u64)
```

The ordering module signs it with the validator's **bridge key**, and the host keeps the signed facts across terms.
A fact lets a withdraw be released after its receipt has left the receipt ring (8,192 events) or after its term
ended. On the spot market the fact has the same form, and its outbound total is that of the withdraw's own asset
(section 7).

**How the outbound total is found.** Every sink turn reads the receipts committed since its last
turn and puts each applied withdraw (op `OP_WITHDRAW` in the receipt, above) into the sink's queue with the
account's outbound total right after it: the committed `sent` less every later withdraw of the account up to the
committed end, all read in that same turn. A withdraw's total therefore never depends on a receipt that commits later,
and the turn never waits for a fact slot: facts are written from the queue in order as the board's 4 fact slots free
up, and the host runs another turn at once while facts keep coming. A release finds a queued withdraw in the queue
(below). The queue holds 65,536 withdraws; when it is full the turn stops before the next withdraw and takes it on a
later turn. At a term's end the driver runs turns until one writes no fact, so the queue is empty when the term's
state is exported.

An earlier version computed the total as the committed `sent` less every later receipt that looked like a withdraw,
and computed it only when a fact slot was free. Oracle cash looked like a withdraw, so a bond after a withdraw made the total too low
and the withdraw was skipped for good; and while the 4 slots were busy the scan waited, so the ring could turn over
and a later withdraw left it unread. A security review found both problems.

**What can still leave a withdraw without a fact** (`fact_counts[1]` counts the positions):

- receipts that left the ring before any turn read them: more than 8,192 events committed between two sink turns
  (the host runs one at least every 20 ms, so above about 400,000 events a second sustained);
- a driver that dies with withdraws queued or unread (the queue is in the card's memory; a new term starts with an
  empty receipt ring).

Such a withdraw blocks its ledger (section 4.3, strict order) until a later release of the same account, signed from
the release floor (section 3.3), pays it, or it is released by hand (section 3.5).

### 3.3 Release signing

A relayer posts a release job to every validator: the withdraw request's bytes, the position where it committed,
the destination token account, Solana's current `set_version`, optionally the validator's own signed fact, and
optionally the **release floor**: `pad32("amoeba/bridge/release-floor/v1")` and a u64, the ledger's `released` on
Solana. The sink (`core_b_bridge_sink.cuh: release`) checks:

- the build has no test faucet (`FAUCET_BUILD` otherwise: a faucet deposit's receipt cannot be told from a withdraw's);
- the request is a `CASH` withdraw of this account and market;
- the destination commitment in the root-signed bytes matches the destination (`WRONG_DESTINATION`);
- **with a fact:** the fact's chain id, market, account, request id, amount and position match; its outbound total
  is taken from it, and the ordering module verifies the fact's signature with its own bridge key before signing;
- **without a fact, queued:** the sink's queue (section 3.2) holds the withdraw at that position with this account,
  request id and amount (`NOT_COMMITTED` otherwise); its outbound total is the one queued;
- **without a fact, not queued yet:** the committed receipt at that position is an applied withdraw of this request
  for this amount (`NOT_COMMITTED`), and the outbound total after it is the committed `sent` minus every later applied
  withdraw of the account still in the ring (`TOO_OLD` if one is no longer there);
- **with a floor:** the floor is at most `outbound_total_after - amount` (`NOT_COMMITTED` otherwise), and the release
  pays `outbound_total_after - floor` in place of the amount. Solana takes it only while its `released` equals the
  floor, so it also pays earlier withdraws of the account whose own releases can no longer be signed, and never more
  than the chain committed. The service's relayer always sends Solana's current `released` as the floor.

It then writes the release message, exactly the program's layout (176 bytes):

```
"amoeba/bridge/release/v1" (24) || program id (32) || mint (32) || recipient (32)
|| outbound_total_after (u64) || amount (u64) || destination (32) || set_version (u64)
```

The ordering module signs it with the bridge key (`core_b_bridge_sign.cuh: tc_term_bridge_turn`). The program id
and mint come from the bridge configuration the driver gives both modules at attach (`CONFIG_BYTES`: chain id,
program, mint).

**The bridge board** (`core_b_bridge_board.cuh`) is a host-mapped page of 16 jobs per validator (the last 4 for
facts). The card trusts nothing on it: the sink copies a job into device memory before any check, writes its verdict
(the checked message) into a device-memory seqlock slot (`Verdicts`), and the ordering module signs only the
verdict's message, never the board's. A job marked checked without a verdict is refused (`NOT_CHECKED`). The host
only moves bytes. Job states: `POSTED` (host) to `CHECKED` (sink) to `SIGNED` (ordering module), or `REFUSED` with a
status.

### 3.4 Release on Solana

Anyone submits a transaction with one or more Ed25519 signature-verify instructions carrying the attesters'
signatures and the program's `Release { recipient, outbound_total_after, amount }`. The service's relayer
(`bridge.py: ValidatorBridge.release_one`) gathers the validators' signatures, checks their keys and weights against
Solana's set, and sends them in one Ed25519 instruction once their weight reaches the threshold.

### 3.5 A ledger blocked by a withdraw with no fact (by hand)

Signs of it: `/v1/l1/backing` lists the account under `stuckReleases`, its release jobs are refused `too-old` or
`not-committed` on every validator, and the ledger's `released` stops below the L1's `sent`. Nothing is lost on the
L1 (`sent` counts the withdraw); only its release cannot be signed by the cards. To unblock it:

1. Find the missing withdraws. For the account, take Solana's `ledger.released`, the validators' facts
   (`fact-*.json` in each validator's fact folder: amount, after, position) and the relay's withdraw records (request
   bytes and position). The first fact whose `after - amount` is above `released` names the gap:
   `after - amount - released` is the sum of the withdraws without a fact before it. Match them to the relay's records
   by position (and the account's committed `sent` at the term's end, which every later fact must add up to).
2. For each missing withdraw, oldest first: check its request (root signature for the account, op `OP_WITHDRAW`,
   amount, destination commitment: `bridge.py: check_withdraw_request`), then build its release message
   (`bridge.py: release_message`) with `outbound_total_after = released + amount`, the request's destination and the
   current `set_version`.
3. Sign that message with 3 of the 4 validators' bridge keys outside the cards (the operator holds all four key
   holders today, section 6) and send `Release`. The program checks the order and the vault as for any release.
4. The ledger then takes the next release, and the facts already signed for later withdraws release as usual.

This is a by-hand release on the operator's own word; there is no tool for it. Keep the evidence of steps 1 and 2.

## 4. What the Solana program checks

### 4.1 Accounts (PDAs)

| Seeds | Holds |
|---|---|
| `["config"]` | kind 1, bumps, `authority` (32), `set_version` (u64), `threshold` (u32), up to 16 attesters (Ed25519 key 32, weight u16) |
| `["mint-state", mint]` | kind 2, decimals, mint, token program, vault, `deposited_total`, `released_total` |
| `["vault", mint]` | The vault token account, owned by the vault authority PDA |
| `["vault-authority"]` | Signs vault transfers (`amoeba_bridge`) |
| `["ledger", mint, recipient]` | kind 3, mint, recipient, `deposited`, `released` (82 bytes) |

Every account starts with a kind byte, so one kind is never read as another (`state.rs: read`).

### 4.2 Instructions

| Tag | Instruction | Signer | Checks |
|---|---|---|---|
| 0 | `Initialize { authority, attesters, threshold }` | The program's upgrade authority (read from its loader-v3 ProgramData) | Once; the set passes `check_set` |
| 1 | `RegisterMint` | Authority | Classic SPL Token or Token-2022; vault sized by the token program (`GetAccountDataSize`) |
| 2 | `Deposit { recipient, amount }` | Depositor | `amount > 0`; counts what arrived; nothing arrived is refused |
| 3 | `Release { recipient, outbound_total_after, amount }` | Anyone | Below |
| 4 | `SetAttesters { attesters, threshold }` | Authority | `check_set`; `set_version += 1`, so every signature made for the old set stops working |

`check_set`: 1 to 16 distinct keys, each of weight at least 1, threshold from 1 to the total weight.

### 4.3 Release

`processor.rs: release` checks, in order:

1. `amount > 0`.
2. The destination is a token account of the mint, owned by the mint's token program, and not the vault.
3. **Attestation** (`attested_weight`, `Tally::add`). It reads every instruction of the transaction through the
   instructions sysvar. For each Ed25519 signature-verify instruction, every signature in it must have its
   signature, public key and message inside that same instruction's data (instruction index `u16::MAX`, offsets in
   range), the message must be exactly this release's 176 bytes under the current `set_version`, and the key must
   be a current attester not counted before. The runtime has already failed the transaction if any Ed25519
   instruction's signature is invalid. The summed weight must reach the threshold (`InsufficientWeight`).
   Instructions of other programs count nothing; a transaction with an Ed25519 instruction over any other message
   fails (`WrongMessage`).
4. **Order:** `outbound_total_after - amount == ledger.released` (`OutOfOrder`). Releases are paid exactly once and
   in order per ledger.
5. **Custody:** the vault holds `amount`, and `deposited_total - released_total >= amount` (`InsufficientVault`).
6. It transfers `amount` from the vault, checks the vault went down by exactly that, and sets
   `ledger.released = outbound_total_after`, `released_total += amount`.

Errors are `0xB000 + BridgeError`. There is no pause, cap, rate limit or time lock.

**Consequence of strict order.** A withdraw that is committed on the L1 but never released blocks every later
release of that account's ledger, until a release signed from the floor (section 3.3) pays it with a later one. This
is why oracle cash (`oracle.md`) has its own counters and does not pass through the bridge.

## 5. The two programs

### 5.1 `amoeba_bridge`

The custody program described in section 4. It is tested with unit tests and LiteSVM integration tests
(`bridge/integration/tests/bridge.rs`). **It has no mainnet deployment.** Devnet deployments have been used for
testing; their addresses are configuration, not protocol.

### 5.2 `amoeba_carryover`

An in-place upgrade of an existing mainnet program that held the AMBA of a retired Solana staking pool. The upgrade
makes it the bridge, so `amoeba_bridge` itself never needs a mainnet deployment.

**Program ID (mainnet): `6EkSbgEH4S2iRsQsrUSeZ2gcc4TDtGy9KqJkaniJE3K5`.**

Tags 0 to 4 are `amoeba_bridge`'s instructions, byte for byte, with the same accounts, release message and error
codes. Differences:

- Every vault is owned by the PDA `["carryover"]` (the original program's), not `["vault-authority"]`.
- `RegisterMint` adopts an existing vault of that owner (the AMBA vault, with what it holds; it must have no
  delegate or close authority) or creates one at `["vault", mint]` (USDC).
- The ledger is 98 bytes: `staked` (u64) and `unbond_ts` (u64) follow `released`. Its first 82 bytes have
  `amoeba_bridge`'s layout, which is what the validators observe.
- The config is followed by the carryover's fields: mint, `sealed`, `entries`, `entitled_total`, `claimed_total`.
- A `Release` also checks that the vault still holds every outstanding deposit plus the unclaimed entitlements
  after the transfer.

Three more instructions:

| Tag | Instruction | Signer | Effect |
|---|---|---|---|
| 5 | `AddEntry { owner, amount, staked, unbond_ts }` | Authority | Before `Seal` only, one per owner (`["entry", owner]`); `staked <= amount` |
| 6 | `Seal` | Authority | Fixes the entries; refused unless the vault covers outstanding deposits plus `entitled_total` |
| 7 | `Claim { recipient }` | The entry's Solana owner | Adds the entry to `Ledger[carryover mint][recipient]`: `deposited += amount`, `staked += staked`, `unbond_ts` kept; logs `ACRYCLM1` |

Empty instruction data, the single byte `0`, or a first byte above 7 returns the original program's status record,
kept for its callers. That record is compiled into the program from a data file that holds holders' data; the
public repository carries only its hash, so this program cannot be rebuilt bit for bit from the public tree.

The staked part of claimed AMBA reaches the L1 through the house maker's credit pool (`carryover.py`,
`credit_gateway.py`), which is outside this document. Futures markets hold USDC as collateral; AMBA deposits are
credited as worm stake on VM-on markets and as AMBA balances on the spot market (section 7).

### 5.3 Deployment status

| Program | Mainnet | Tests |
|---|---|---|
| `amoeba_bridge` | Not deployed | Unit tests; LiteSVM (USDC classic, AMBA Token-2022 with fee; weights and thresholds; forged, foreign-message, duplicate and out-of-range signature instructions; replays, order, the vault bound) |
| `amoeba_carryover` | Deployed as the upgrade of `6EkSbgEH…`; its config account is initialized | LiteSVM against the original program's binary and the real mint and vault layouts |

The deployed configuration can be read from the `["config"]` account. It names four attesters of weight 1 with a
threshold of 3.

## 6. Who can sign a release today

Stated plainly, as of this code:

1. **The attesters.** A release needs Ed25519 signatures of attesters whose weight reaches the threshold: 3 of the
   4 configured keys. In the intended deployment these are the four validators' bridge keys, each derived on a card
   from its key holder's secret (`keys-and-identity.md`). The validators sign only releases their own committed
   state supports (section 3.3).
2. **One operator.** All four validators, their key holders and the relayer are run today by a single operator. The
   3-of-4 threshold therefore protects against faults and a single compromised process, not against that operator.
3. **Host compromise.** A validator's term driver owns the CUDA context that holds the bridge key, and any process
   with the key holder's uid can obtain the bridge secret through the holder's socket. A compromised validator host
   can sign any release as that validator.
4. **The authority.** The bridge authority can replace the whole attester set at any time with `SetAttesters`, and
   the program's upgrade authority can replace the program. On mainnet one key holds both roles. That key alone can
   therefore install its own attesters and drain the vault, or upgrade the program. There is no time lock, delay,
   multisig or pause in the programs.
5. **No independent check on Solana.** Solana cannot verify the L1's state or its Falcon signatures. It verifies
   only the attesters' Ed25519 signatures, the order of releases and the vault's balance.

Everything here holds for AMBA as for USDC (section 7): one attester set signs both assets' releases.

Deposits are credited when 3 validators' hot keys sign observations (kind 12 for USDC, kind 23 for AMBA). Each
validator's observation is only as good as its own RPC endpoint and host; a lying endpoint or host is a lying
validator. On mainnet the four endpoints belong to four different providers and each observation needs a second
provider's agreement, so faking a deposit takes all four providers (or the hosts); one provider that is down or
disagrees stops two observers, which halts deposits (not withdrawals) until it recovers. The number 3 is a fixed
constant (`bridge_chain.cuh: QUORUM`), not computed from the committee's weights.

## 7. AMBA

AMBA uses the same program, recipients, attesters and release message as USDC, on the AMBA mint, whose vault is the
one the carryover program adopted (section 5.2). Its ledgers have the carryover program's 98-byte form, and the
validators read all of it: `staked` and `unbond_ts` follow `released`. The bridge configuration the driver gives both
card modules is then 128 bytes, the AMBA mint after the chain id, program and collateral mint
(`core_b_bridge_board.cuh: CONFIG_BYTES`). With no AMBA mint configured both AMBA jobs are refused `NOT_CONFIGURED`.

Where AMBA lands:

| Market | Credited to | Leaves by |
|---|---|---|
| A VM-on futures market (`TC_WORM_VM=1`) | The owner's worm-stake funds in the market's Worm VM v2 bank, `funds[owner]`, counted in `amba[owner] = {received, sent}` ([worm.md](worm.md), section 6.3) | `FUNDS_OUT`, a `WORM_CONTROL` the owner's root signs |
| The AMBA/USDC spot market | The account's AMBA balance, counted in its own `received` and `sent` for AMBA ([markets.md](markets.md)) | A `CASH` withdraw naming AMBA, released as in section 3 with the AMBA mint |

Futures markets never take AMBA as collateral.

**The AMBA figure.** Validators observe `deposited - staked` of the account's AMBA ledger, not `deposited`. A
carryover `Claim` adds its staked part to both; that part is counted in the house maker's credit pool, so it never
also becomes worm stake or spot balance. A ledger with `staked` above `deposited` is no ledger (`NOT_A_LEDGER`).

**Observation (board job `OBSERVE_AMBA`, 6).** As in section 2, each validator's host reads the account's AMBA ledger
from its own source (with the same second-provider check on mainnet) and posts its 98 bytes. The sink
(`core_b_bridge_sink.cuh: observe_amba`) checks that it is a ledger of the AMBA mint, that its recipient is the
account's recipient (on a VM-on market the account must have a key: AMBA there has no opening form), and that the
figure is above what the chain already credited. The ordering module signs, with the term's hot key (purpose
`HOT_DEPOSIT_AMBA`, a receipts-purpose domain the chain checks against the genesis hot keys):

```
pad32("amoeba/bridge/deposit-amba/v1") || chain id (32) || market (u32) || account (u32) || figure (u64)   (80 bytes)
```

On the spot market a job with a key hash after the ledger is an AMBA opening deposit of a keyless slot, checked as
the opening deposits of section 2 and signed as

```
pad32("amoeba/bridge/open-amba/v1") || chain id (32) || market (u32) || account (u32) || figure (u64)
|| key hash (32)                                                                                        (112 bytes)
```

**Certificate (kind 23, `WORM_FUND`).** A relayer joins the observations of at least 3 validators into a kind 23
request, kind 12's form under kind 23: the header (kind 23, nonce and session zero, body length 64), the body
`total` (u64) and 56 zero bytes (on the spot market an opening deposit's key hash in bytes 8..40, as kind 12's),
and 3 to 8 entries of 73 bytes over the AMBA messages. Execution checks it as kind 12 (`worm_vm_fund.cuh: fund_refusal` on a
VM-on market, `bridge_chain.cuh: deposit_refusal` on the spot market): form, chain id, market, account, the quorum of
granted hot keys over figures at or above `total`, and `total` above what was credited (`ALREADY_EXECUTED`). Applied,
it takes one position and credits `total - received`. Its request id covers the header and body, so two certificates
for one total are one credit, and `received` carries across terms.

**Release (board job `RELEASE_AMBA`, 7).** On a VM-on market AMBA leaves the bank by the owner's `FUNDS_OUT`: the
amount, `after`, which is the owner's AMBA `sent` once it applies, and the 32-byte destination token account, all
inside the root-signed bytes. Once it applied, a relayer posts its signed bytes (with a paired root's last
`SLH_PART`), its position and optionally the release floor. The sink (`core_b_bridge_sink.cuh: release_amba`) checks
that the request is a root `FUNDS_OUT` of this account, chain and market; that the receipt at that position is this
account's applied `WORM_CONTROL` of that nonce and that request id (or of the last piece that names it); that `after`
is within the bank's committed `amba[owner].sent`; and that the job's destination is the request's. It writes the
release message of section 3.3 with the AMBA mint in place of the collateral mint, for `after` and the amount (from
the floor up to `after` when a floor is given), and the ordering module signs it with the bridge key. No withdraw
fact is needed: the request names its own outbound total.

**The spot market's withdrawals.** On the spot market both assets leave by a `CASH` withdraw whose `side` names the
asset, through the release job of section 3.3 (`core_b_bridge_sink.cuh: release`). The sink refuses a side above 1
(`NOT_A_WITHDRAW`) and an AMBA withdraw when no AMBA mint is configured (`NOT_CONFIGURED`). It reads the asset from
the request and from the receipt word (`op | side << 8`, section 3.1), counts only later withdraws of the same asset,
takes the outbound total from that asset's own `sent` (`base_sent` for AMBA, `quote_sent` for USDC), and writes the
release message with that asset's mint. The withdraw facts of section 3.2 keep one running total per account and
asset (`core_b_bridge_facts.cuh: scan`), so a withdraw of one asset never moves the other's total.

**Into the credit pool.** An owner's pool id is its first root key's v1 recipient (`bridge.recipient`), the ledger
its carryover claims go to. AMBA deposited on Solana to that recipient (`POST /v1/l1/bridge/deposit-transaction` with
`asset: AMBA, to: pool`) is no market's: no validator observes it for a chain. The gateway reads the free part of that
ledger (`deposited - staked`: the owner's deposits and its claims' rewards) and appends a `deposit_amba id total slot`
line whenever it passed the log's last total (`carryover.Carryover.poll_deposits`: every id the log names and every one
asked for by `POST /v1/stake/deposit`, once a minute on mainnet). The pool credits the difference as the id's free AMBA
(`credit.rs: Event::DepositAmba`), counted as come in for `WithdrawAmba`; from there it stakes, backs the house's credit,
or goes to a market's oracle staking list (`oracle_in`). Only in the validators' mode: with the gateway's own bridge the
same figure is that bridge's AMBA cash, moved in by the owner's `bridgeAmba`. Like the `carryover` lines, these are the
gateway's reading of Solana; what leaves the pool to an AMBA market is checked by each validator against its own reading
of the same ledger: an id's exits are at most that ledger's `deposited` (`driver/pool_exits.py`,
`bridge_validators.amba_claimed`).

**On Solana** nothing differs: the program checks an AMBA release as any release, against the AMBA ledger. A deposit
counts what arrived in the vault, so a transfer fee is never credited; a release's destination receives the amount
less any transfer fee the mint charges.

**Service.** `POST /v1/l1/bridge/deposit-transaction` and `withdraw` take `asset: AMBA`
([transactions.md](transactions.md)); the relayer (`bridge.py: ValidatorBridge`, `relay_funds`, `withdraw_amba`)
joins observations into kind 23 and posts the releases. `GET /v1/l1/backing` adds an AMBA part: for every account
with bridged AMBA, its ledger's `deposited - staked` is at least what the chain credited and its `released` no more
than what the chain sent out (on the spot market, plus the ledger's `staked`); and the vault holds at least the
ledgers' outstanding AMBA and the carryover's unclaimed entries. On the spot market the check covers both assets:
its USDC side (`total_quote`) as any market's collateral, and its AMBA side (`total_base`), which must equal the AMBA
its accounts received less what they sent. No AMBA recipient may be counted by two chains (`bridge.py: amba_backing`).

## 8. Shared USDC between markets

In transfer builds (`TC_MARKET_TRANSFER=1`, the futures markets' production bundles) USDC moves from one futures
market to another without leaving the L1. The account's root signs a debit on the source market (`CASH` with
`OP_TRANSFER_OUT`), and the validators sign its credit on the destination (the transfer credit, kind 13). The request
formats are in [transactions.md](transactions.md#shared-usdc-transfers) and the market rules in
[markets.md](markets.md#usdc-between-markets). Nothing moves on Solana: both markets' USDC is in the same vault, and
a transfer moves a claim from one market's counters to another's.

**The registry.** The markets that exchange USDC are listed in one validator-approved byte string, which every
member market's opening carries (`bridge_validators.py: transfer_group, parse_group`):

```
pad32("amoeba/xfer/group/v1") || Solana cluster genesis hash (32) || program (32) || mint (32)
|| the four validators' bridge keys (4 x 32) || home market (u32) || N (u32)
|| N x ( market (u32) || roots (u32) || chain id (32) )                                    (264 + 40 N bytes)
```

The entries are sorted by market id, each with a distinct chain id and a positive root count, and the home market is
one of them. The gateway sends a deposit that names no market to the home market, which takes bridge deposits in
every phase. A registry grows only by an upgrade at a term end that keeps the first 260 bytes and every entry and
adds markets above every registered id ([markets.md](markets.md#usdc-between-markets)). Each market's transfer
section holds one lane per entry: the entry, the out sequence and running total, the in sequence and running total,
and a link hash over the lane's facts (`transfer.cuh`).

**The fact.** For every accepted `OP_TRANSFER_OUT`, each validator's sink writes a transfer fact
(`core_b_bridge_sink.cuh: write_transfer_facts`; `transfer.cuh: fact`), and the ordering module signs it with the
validator's bridge key:

```
pad32("amoeba/xfer/fact/v1") || source chain id (32) || destination chain id (32)
|| source market (u32) || destination market (u32) || source account (u32) || destination account (u32)
|| sequence (u64) || amount (u64) || lane total after (u128) || request id (32) || open tag (u64)       (184 bytes)
```

A validator's host publishes a signed fact only once one of its own certified checkpoints holds the debit
(`bridge_validators.py: BoardHost.covered`). Production writes no vote to disk, so a chain that reopens after every
validator lost its memory reopens from its newest certified checkpoint; waiting for one means a reopened chain
always holds every debit a destination could have credited. The wait is off the ordering and voting path.

**The observation.** Each validator's host posts the fact to its own sink on the destination market (board job
`OBSERVE_TRANSFER`). The sink (`core_b_bridge_sink.cuh: observe_transfer`) checks that the fact is for this chain,
market and account; that its source is an entry of the registry with the chain id the fact names, and the source
account below that entry's root count; that it carries the signature of the registry's bridge key for this
validator's own role; that its sequence number is the lane's next; that its lane total after is the lane's credited
total plus the amount; and that its open tag is 0 or a funding tag. The ordering module then signs, with the term's
hot key (purpose `HOT_TRANSFER_IN`):

```
pad32("amoeba/xfer/in/v1") || destination chain id (32) || source chain id (32) || destination term's genesis id (32)
|| destination market (u32) || source market (u32) || account (u32) || 0 (u32)
|| sequence (u64) || amount (u64) || H(fact) (32) || open tag (u64)                                      (200 bytes)
```

**The credit.** The gateway's relay (`shared_usdc.py`) joins 3 or 4 observations into the transfer credit and sends
it to the destination. Each validator observes only a fact that its own bridge key signed on the source, so a credit
stands on three validators' own records of the debit. The observation names the destination term's genesis id, and
the credit is checked against that term's hot keys, so a set of observations is valid only in its term; the lane's
sequence number makes a repeated credit `ALREADY_EXECUTED`.

**In flight.** A debit that is not yet credited is the source lane's out total less the destination lane's in total.
The invariant of section 1 counts it, and `GET /v1/l1/backing` reports it with each market's balance
(`shared_usdc.py`).

A market outside the registry is held (`service.py --transfer-hold`): its USDC enters and leaves only through its own
deposits and withdrawals. The spot market is held: its build refuses `TC_MARKET_TRANSFER`.

## 9. Not built, or not on the production path

- Attester set changes signed by the current attesters (a release-style message chained by set version). Today only
  the authority changes the set.
- AMBA as collateral of the futures markets. AMBA enters a futures market only as worm stake (section 7).
- The gateway-mode cash list (`POST /v1/l1/bridge/transfer`). In validators mode the service refuses it
  (`bridge.py: ValidatorBridge.transfer`): USDC moves between futures markets by shared-USDC transfers (section 8),
  and into or out of a held market only through Solana.
- Shared USDC on the spot market (section 8).
- Independent operators for the validators.
