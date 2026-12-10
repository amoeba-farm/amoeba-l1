# Amoeba L1: overview

The Amoeba L1 is a validator network for order-book markets in which the protocol runs on GPUs. Each validator
holds its markets' state in GPU memory. Its GPU checks signatures, orders requests, votes, executes trades and
computes state roots. The host CPU starts the GPU programs, moves bytes between the network and the GPU, keeps
keys until they reach the GPU, and writes copies of state to disk. It does not decide what the chain does.

This page is the entry point. It describes the architecture in one place, states the rule about the CPU, lists
the other documents, and says what is implemented, what is designed only, and what is absent.

The code was developed under the name "Tensor Chain". Many identifiers still say `tensor` or `tc_`, and the
production kernels live in files with `core_b_`, `_fixture` and `_selftest` names. Those names are historical.
This documentation says which files run in production.

## Terms used in these documents

| Term | Meaning |
|---|---|
| Validator | One of the committee members that vote. In production there are four, each with one GPU. |
| Market | One product's order book and accounts. Each market runs as its own chain with its own consensus. |
| Term | A period of one market's chain with a fixed committee and a fixed leader. A chain is a sequence of terms. Each term has its own genesis, which commits to the term before it. |
| Leader | The validator that orders requests during a term: validator role 0. |
| Follower | Any other validator (roles 1, 2, 3). |
| Range | A batch of ordered requests that the validators vote on as one unit. |
| Ordering kernels | The GPU module that receives requests, forms ranges, distributes them and runs the votes. Built as the ordering cubin. |
| Execution ("sink") kernels | The GPU module that executes committed ranges: authorization, matching, collateral, state roots, receipts. Built as the sink cubin. |
| Driver | The Python program that loads both cubins into one validator process, attaches the network rings and runs the host loop. |
| Service | The Python program (`service.py`) that runs terms back to back for each market, frames client requests, checks results, and serves the HTTP API. |
| Hot key | An Ed25519 key that a validator's Falcon root key grants for one term. Votes and result certificates are signed with hot keys. |
| Bundle | The built production artifact: cubins, host libraries and the driver, with a `SHA256SUMS` file. |
| Core B | The name of the current pipeline: ranges are ordered and voted on first, then executed. Files named `core_b_*` belong to it. |
| USDC, AMBA | The two Solana tokens the bridge carries. USDC is the markets' cash; AMBA is the project's token, the base asset of the AMBA/USDC spot market and the stake of Worm VM v2 owners, which stakers delegate to oracle sources and which backs the house maker's credit line. |

## Architecture

```
            clients (signed requests, UDP)                 HTTP clients
                       |                                        |
                       v                                        v
   +--------------------------------------------------------------------------+
   | service.py: gateway (frames and forwards requests, checks certificates  |
   | and row proofs, replays the book as a cross-check), HTTP API, terms     |
   +--------------------------------------------------------------------------+
            | starts one term at a time per market (genesis.py, then the driver)
            v
   +-------------------+   +-------------------+   +-------------------+   +-------------------+
   | validator 0       |   | validator 1       |   | validator 2       |   | validator 3       |
   | (leader)          |   |                   |   |                   |   |                   |
   | host: driver,     |   | host: driver,     |   |  ...              |   |  ...              |
   |  UDP bridge,      |<->|  UDP bridge,      |<->|                   |<->|                   |
   |  vote file writer |   |  vote file writer |   |                   |   |                   |
   | GPU: ordering +   |   | GPU: ordering +   |   |                   |   |                   |
   |  execution kernels|   |  execution kernels|   |                   |   |                   |
   +-------------------+   +-------------------+   +-------------------+   +-------------------+
            ^                        ^
            | keys at term start     |
   +-------------------+   +-------------------+
   | key holder 0      |   | key holder 1      |  ... one long-lived key holder per validator
   +-------------------+   +-------------------+
```

Each term also starts a fifth endpoint, an observer (role 4). It is an independent client process in its own
CUDA context that follows the term's certificates. It votes on nothing.

### On the GPU

Each validator process runs two GPU modules in its own CUDA context on its own card.

- **Ordering kernels** (ordering cubin, root source `core_b_term_bridge_selftest.cu`). The leader takes signed
  requests from network rings, checks them, and places them into ranges in arrival order. It sends each range's
  body to the followers. All validators verify bodies, sign PREPARE and COMMIT votes with their hot keys, and form
  certificates from a quorum by weight. The leader closes a range after a short wait or when it is full. See
  [consensus.md](consensus.md).
- **Execution kernels** (sink cubin, root source `core_b_live_sink.cu`). They execute each committed range against
  the market state held in GPU memory: authorization and nonces, the order book, collateral, settlement, and the
  house maker's quotes. They produce the state root, the receipt root, per-request reply rows, result
  certificates and row proofs. They also write background checkpoints and the term-end state export. See
  [state-commitments.md](state-commitments.md), [receipts.md](receipts.md), [transactions.md](transactions.md) and
  [markets.md](markets.md).
- **Key holder module** (`key_holder.cu`). A small standalone module, loaded by each validator's key holder
  process, that makes hot-key grants and SLH-DSA signatures on the card that holds the validator's keys. See
  [keys-and-identity.md](keys-and-identity.md).

### On the host

| Host piece | What it does | What it does not do |
|---|---|---|
| Driver (Python, in the bundle) | Loads the cubins, allocates GPU memory, launches kernels, attaches rings, copies the term's genesis files to the card, writes exports and checkpoints the card produced | Decide, order, verify, vote or execute |
| UDP bridge (`udp_bridge.cc`) | Moves whole frames between UDP sockets and GPU rings | Parse frames, verify, reorder or drop by content |
| Vote file writer (`nodisk_vote.c`) | Copies each vote record the card has already sent into an audit file, in the background | Anything the card waits for before voting |
| Key holder (`validator_keys.py`) | Makes each validator's Falcon root key from `getrandom()`, moves it to the card, answers grant requests, issues the term's secret to the driver once | Compute hot keys on the host (the card does) |
| Service (`service.py`, `genesis.py`) | Builds each term's genesis, starts the driver, frames client requests, verifies certificates and row proofs, replays the book independently, serves `/v1` | Sign for user accounts (in production it signs for none), order or match |
| Oracle and credit services | Run the oracle's rules (and, with the credit profile, the AMBA credit pool) on the CPU; hand the cards rows to import | Write chain state directly |

The details are in [runtime.md](runtime.md).

## The CPU rule

The design rule is: **protocol logic never runs on the CPU.** Signature checks, ordering, votes, certificates,
execution, state roots and the checks on imported values run on the GPU. The host is a byte pipe and a
resource manager.

The host does these things, and they are where a reader should look for trust outside the GPU:

1. **It moves bytes.** The UDP bridge reads only a record's length, lane and address fields. The GPU decides
   what to accept and where to send.
2. **It holds keys before the card does.** The key holder generates each validator's Falcon-512 root key on the
   host with the Falcon reference library, in locked memory, then moves it to the card and erases the host pages.
   All hot-key grants are computed on the card.
3. **It writes copies.** The vote file, the body archive and the background checkpoints are written by host
   threads, off the voting path. Nothing on the voting path waits for a disk.
4. **It supplies time.** The host clock stands in for a validator's own clock. The chain has no agreed clock.
5. **It runs the oracle.** By design, the oracle's rules run on the CPU. Its results reach a market only as
   ordered requests and as rows that each validator's driver posts into its own card's import ring. Each card
   compares the leader's import with its own row and does not vote for a mismatch. See [oracle.md](oracle.md).
6. **It carries state between terms.** At a term's end each validator's card exports its committed state. The
   service takes the state that a quorum by weight exported identically, builds the next term's genesis from
   it, and starts the next term. The next term's cards check the opening against the term-end statement that
   the previous term's validators signed on their cards. See [runtime.md](runtime.md).

## Document map

| Document | Contents |
|---|---|
| [overview.md](overview.md) | This page |
| [consensus.md](consensus.md) | Terms, ranges, votes, certificates, quorums, the fixed leader |
| [code-map.md](code-map.md) | Where each part lives in the code, and what to search for first |
| [receipts.md](receipts.md) | Reply rows, result certificates, row proofs, arrival evidence |
| [transactions.md](transactions.md) | Request formats, kinds, signatures, nonces, sessions |
| [state-commitments.md](state-commitments.md) | State roots, receipt roots, the opening hash, the term-end statement |
| [markets.md](markets.md) | Products, ticks, the book, collateral, settlement, quarter markets, USDC between markets, the AMBA/USDC spot market |
| [keys-and-identity.md](keys-and-identity.md) | Account keys, validator root and hot keys, SLH-DSA identity |
| [oracle.md](oracle.md) | The oracle services, board definitions, imports, marks, settlement values, the house's revenue |
| [bridge.md](bridge.md) | Moving assets between Solana and the L1 |
| [runtime.md](runtime.md) | How a validator runs: kernels, host programs, genesis, terms, durability |
| [building.md](building.md) | How the production bundle is built, its known reproducibility gaps, and testing |
| [worm.md](worm.md) | Maker slots, the house worm, and the Worm VM v2 |
| [open-questions.md](open-questions.md) | Product and protocol questions that are still open |

## What is implemented

"Implemented" means the production build compiles it in and the production profile turns it on. "Designed"
means a written specification exists but production does not run it. "Absent" means neither.

| Area | Status | Notes |
|---|---|---|
| GPU ordering, voting and certificates per market | Implemented | Fixed leader per term; quorum by weight; Ed25519 hot keys granted by Falcon roots |
| GPU execution, state roots, receipts | Implemented | One execution module per validator process |
| Result certificates and row proofs | Implemented | `TC_ROW_PROOFS=1` in the production profile |
| Terms that carry state forward | Implemented | Genesis per term, opening hash, term-end statement checked by the next term's cards |
| Range ring (a term without a fixed length) | Implemented | `TC_TERM_RANGE_RING=129` |
| Requests from any client address | Implemented | `TC_OPEN_CLIENTS=1` |
| Validator key holders | Implemented | Keys never written to disk; a restart is a new identity |
| No disk on the voting path | Implemented | `TC_TERM_NODISK=1` |
| Background checkpoints | Implemented | Every `TC_TERM_CHECKPOINT_S` seconds (10 in the bundle) |
| UDP transport through a host byte pipe | Implemented | `udp_bridge.cc` and GPU rings |
| Validators on separate hosts | Implemented | A roster file; one validator per host |
| GPUNetIO (the GPU driving the NIC directly) | Absent | Deferred. Packets go through the UDP bridge, and the production build compiles without NVIDIA DOCA |
| Simulated GPU NIC | Test only | Not in the production include closure |
| In-term leader change | Absent | A lost leader ends the term; the next term starts fresh |
| A validator rejoining mid-term | Absent | It sits the term out and rejoins at the next one |
| Oracle on the validators, settlement at expiry | Implemented | CPU services, GPU imports; see [oracle.md](oracle.md) |
| Bridge to Solana | Implemented | See [bridge.md](bridge.md) |
| House maker (worm slot 0) through the on-chain guard | Implemented | `TC_WORM_VIEW=1`, `TC_WORM_GUARD=1` |
| Worm VM v2: owners' maker models run in consensus | Implemented | `TC_WORM_VM=1` in the VM-on production profiles: upload, registration, the tick, stake from bridged AMBA, owner ops and `RETIRE`; see [worm.md](worm.md) |
| AMBA/USDC spot market | Implemented | `TC_SPOT=1`, its own market chain; see [markets.md](markets.md) |
| Quarter markets and USDC between markets | Implemented | A market per product and quarter, listed ahead of its quarter; shared USDC (`TC_MARKET_TRANSFER=1`) moves users' USDC between futures markets; see [markets.md](markets.md) |
| Oracle boards as data, one per quarter | Implemented | Board definition files; the house's revenue funds its market's board; see [oracle.md](oracle.md) |
| Stake-weighted committee, outside validators | Absent | Production weights are fixed at 1, 1, 1, 1 |
| Agreed on-chain time | Absent | Host clock stands in |
| Fees and ingress allowances | Absent | |
| Self-trade prevention in the core matcher | Absent | Self-trades are allowed |
| Reproducible bundle with published hashes | Partial | See [building.md](building.md) for the gaps |
| Public replay verifier | Absent | Planned |
