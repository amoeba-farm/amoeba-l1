# tensor-view

A read-only, client-side reader of the Amoeba L1's certified history, after
the fact. It reads the journal archive files and the node's stdout lines that
are mirrored to the dev VM, re-derives each market's events, fills, book and
balances for display, cross-checks that against the chain's own reports, and
serves the result over HTTP in the shapes the dev website already reads. It is
the backend of the view-only dev site.

It is **not** a validator, not a reference matcher and not part of the chain.
It runs on a CPU after the chain has certified its history; nothing it
computes goes back to the chain, and it takes no orders: every POST and every
transaction, faucet, quote or RPC path is answered 404. It does not depend on
`tensor-gpu` (the journal framing is reimplemented here).

```bash
tensor-view serve --mirror MIRROR_DIR --listen 127.0.0.1:4710 \
  --market 1=RAMX --market 2=NANDX --market 3=BATX
tensor-view check SAMPLE_DIR --market 1=RAMX   # one pass, printed summary
```

`--worm-vm-open ID=SPEC` (repeatable, optional) marks market `ID` as a Worm
VM v2 market and gives its opening: `TC_TERM_WORM_VM_OPEN`'s form
(`funds;allocations;units;margin_bps[;params[;mark]]`) and then this reader's
own seventh field, `rows` (`account=collateral atoms,...`), the funded
market's opening collateral. Neither is in `genesis.json` yet.

## Inputs

`--mirror` is either a directory of genesis directories (each with
`archives/`, `stdout.jsonl`, `arrivals.tsv`, `genesis.json`; links such as
`current` are skipped) or one such directory. The files are polled every
250 ms and read as they grow; everything is kept in memory and rebuilt from
the mirror at start. Nothing in the mirror is written, renamed or deleted.

## What it does with them

1. **Framing** (`framing.rs`): the archive files joined in name order are the
   journal log; every group's header and body CRC-32C, every entry's CRC-32C,
   the group sequence and each journal's offsets are checked. A failure stops
   reading at that point and is reported (`/v1/l1/status` `mirror.logError`).
2. **Records** (`journal.rs`): each validator's journal is checked record by
   record: header digest, footer hash, sequence, previous-record hash, domain,
   genesis, market and validator. Payloads are decoded as far as needed
   (`encode_command`): nodes and their events (STORE_PREFIX, LEADER_PROPOSAL,
   CATCH_UP_NODE, CERTIFIED_HISTORY), DECISION's commit certificate node,
   FALLBACK's root, CATCH_UP_COMMIT's checkpoints. Node ids are recomputed.
3. **Committed chain** (`chain.rs`): each journal's last committed node (its
   DECISIONs, a FALLBACK moving it back, a catch-up commit); the head is the
   highest of those; the chain is followed back through parents. A journal
   naming a committed node off that chain is counted (`conflicts`).
4. **Replay** (`auth.rs`, `market.rs`): ports of the ordered admission rules
   (`protocol/auth.cuh`) and the market rules (`tc.cuh`) re-apply the
   certified events in stream order. Every event of a certified node must be
   admitted and node positions must follow; otherwise the replay stops there
   and says why. Fills and outcomes are not stored by the chain (only their
   hashes), so this replay is how the trade list and book are shown. It is
   for display and cross-checking only.
   A market opened with `--worm-vm-open` replays as a funded Core B market
   (`co_admits`, collateral fills) with Worm VM v2's kinds 19-22
   (`worm.rs`): uploads, REGISTER, CONTROL, and the leader's TICK rows go
   through the reference crate's own transitions (`tensor_worm_vm::coreb`:
   staging, registry, `apply_tick`), and their effects are written back to
   the book as the sink's market view writes them. A TICK at P places its
   orders inside its own event, the j-th at P + j (since 9 December; kind 23,
   the slot rows before that, is MALFORMED). There a row that is not applied
   takes no position, as on the chain (counted, `rowsNotApplied`); the node
   must still end at its position. Each position's format B event leaf is
   kept as the history (a TICK's binds the manifest head after the whole
   tick, each placement's `coreb::leaf::placement_leaf`), which a TICK takes
   as its block hash.
5. **Tentative**: stored nodes that extend the committed node along a single
   path are replayed on a copy and shown with `final: false`.
6. **Cross-check** (`report.rs`): for every `runtime-start`, `-progress` and
   `-stop` line, the replay's balances, live-order count and node id at that
   market's `client_committed` position must equal the line's `accounts`,
   `live_orders` and `client_node`. Counted per market (checked, matched,
   mismatched, pending until the replay reaches the position, skipped when the
   observer had no node); the first mismatch is logged in full; serving goes
   on, marked unverified.

## Not verified

"Committed" here means: the validators' own DECISION records, with the
journals' framing and hash chains checked and the replay cross-checked against
the chain's reported balances, live orders and node ids. Nothing more. Not
verified (the same list `/v1/l1/status` gives as `notVerified`):

- Certificate signatures: neither Falcon nor Ed25519 signatures of DECISION or
  checkpoint certificates are checked.
- Request signatures (Falcon roots, Ed25519 sessions), and a granted session
  key's point validity: the GPU checked them; this reader takes them as given.
- State roots: `node.state` and `node.history` (commitment format 2) are not
  recomputed.
- A CATCH_UP_COMMIT's covered node is approximated, without signatures.
- Tentative events are shown only along one unambiguous path of stored nodes
  extending the committed node; they may never be committed.
- Worm VM v2 markets: this journal reader is format A (node ids, history),
  and a VM-on market is format B, so such a market is replayed from rows, not
  yet from its journals. CASH, bridge deposits (12), imports (7, the mark
  among them) and placements (8) are not decoded; Core B's root and session
  counts are build parameters, taken here as one per account slot.

Times are when this VM received the archive file carrying a node
(`arrivals.tsv`, else the file's mtime); the chain has no timestamps.

## View conventions (display only; the chain has no units, names or expiry)

- A limit order at price p is the full-range claim `lo 0`, `hi 1023`
  (`grid`), `entryValue p`, `stepValue 1`, `valueDecimals 0`, `k 10000`
  (one tick × one lot shows as $0.01), `lotUsdPerPoint 0.01`. There is no
  collateral, cap or settlement: `escrow`, `reserved`, `backing`, `custody`
  and a claim's `cost` and `maxPayout` are `"0"`, `payoutAtIndex`,
  `pnlAtIndex` and `exit` are null. Premiums and `volumePremium` are real
  fills' ticks × lots × k.
- Markets: `l1-<id>` for the newest genesis, symbols from `--market`;
  `productId` is the symbol's bytes zero-padded to 32, hex. `status open`,
  `tradable true` (the site then draws it live; it has no ticket in view-only
  mode), `expiryTs` 4102444800 (2100-01-01, no expiry), `period`
  `l1-<genesis8>`, `index null`, no maker, credit, pool or settlement.
- A restart with a new genesis: the newest genesis is `l1-<id>`; an earlier
  one is `l1-<genesis8>-<id>`, listed only with `?all=1`, `closed: true`,
  `status settled`, `tradable false`, label `<SYMBOL> L1 <genesis8>`. The
  newest market's trades and candles continue the same market id's earlier
  fills, each trade carrying `genesis`.
- Trades: one per fill, `signature` `<genesis8>-m<id>-p<taker position>-f<n>`,
  `slot` the taker event's position, `ts` seconds (`tsMs` milliseconds),
  `final`, `taker`/`maker` (`l1-account-N`), `makerSlot` (the maker order's
  position). Book `slot` is the committed position; `?tentative=1` shows the
  tentative book.
- Accounts `l1-account-0|1`: per market `trader.free` = cash ticks × 10000
  atoms, the real figures in `l1 {netLots, cashTicks}`, one claim for the net
  position (long/short, `lots` = |net|, entry =
  |cash| / |net| where the signs make it an average price, else `"0"` with
  `entryMeaningful: false`), and the account's resting orders.

## Endpoints

| Path | Answer |
|---|---|
| `GET /v1/config` | `cluster amoeba-l1`, `rpcUrl null`, no programs or mint, and `l1 {viewOnly, genesis, profile, backend, markets, accounts}` |
| `GET /v1/markets[?all=1]`, `/v1/markets/:m` | market views as above |
| `/v1/markets/:m/book`, `/depth`, `/trades`, `/candles`, `/index` | committed book (sources of kind `order`); depth of the full-range shape (empty for any other); fills newest first with `before` paging; candles from final fills; index: no points |
| `GET /v1/accounts/:owner` | as above; any other owner: no markets |
| `/history`, `/earn`, `/earn/activity`, `/portfolio`, `/stake` of an account; `/v1/earn`, `/v1/stake`, `/v1/news`, `/v1/leaderboard` | empty forms the site already handles (`items: []`, `vault: null`, `pool: null`, `stories: []`, an empty board) |
| `GET /v1/wallets/:owner/usdc` | a zero balance |
| `GET /v1/oracle/public-snapshot` | 503 `ORACLE_SNAPSHOT_PREPARING` |
| `GET /v1/stream?market=` | SSE `book` on connect and on change, `trade` per new fill, keep-alive every 15 s; `?owner=` alone: keep-alive only |
| `GET /v1/markets/:m/worms[?limit=]` | a Worm VM v2 market's bank at its committed position: active count, manifest head and length, subroot (zero when none is active, as the validators' `worm vm watch` lines), worms (owner, sub-account, stake, status active/paused/stopped), owners' funds; its ticks newest first with the manifest head and subroot after each; `vm: false` on any other market |
| `GET /v1/l1/status` | per market: committed/tentative positions, each validator's reported committed/executed/view/state and its journal as read, the observer, the cross-check counters, replay issues; mirror progress and age; what is and is not verified; earlier geneses |
| everything else, and every POST | 404 |
