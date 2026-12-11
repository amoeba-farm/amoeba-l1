# Runtime: how a validator runs

This document describes the processes, GPU modules, rings and files of a running production validator, and how
the service runs one market's chain as a sequence of terms. Protocol rules (votes, certificates, roots) are in
[consensus.md](consensus.md) and [state-commitments.md](state-commitments.md). Terms used here are defined in
[overview.md](overview.md).

Everything here describes production unless a passage says otherwise. Production runs the VM-on credit profiles in
`service/profiles/`: `production-credit-vm` for a futures market's terms on the base format,
`production-credit-vm-transfer` for its terms with the transfer section (shared USDC), and
`production-credit-vm-spot` for the AMBA/USDC spot market. The first two are `production-credit` (`production` plus
the credit line and oracle cash) with the Worm VM v2 on (`TC_WORM_VM=1`). The spot profile is the same build with
`TC_SPOT=1` and without the switches `TC_SPOT` refuses. Switches are named as the code names them.

## 1. Processes

One market's chain, during one term, is these processes:

| Process | Started by | Lifetime | Program |
|---|---|---|---|
| Service, on the first host | you, or the start script's loop (`start.sh`) | until stopped; restarted after an exit | `service.py` |
| Key holder, one per validator, on that validator's host | `hosts.py up --holders` (on the first host also `start.sh`) | outlives every term and every service restart | `validator_keys.py serve` |
| Hub (first host) and agent (every host) | `hosts.py up` (on the first host also `start.sh`) | outlive every term | `multihost.py hub`, `multihost.py agent` |
| Term driver | the service, once per term | one term | `cb_term_bridge_process_gpu.py` |
| Validator endpoint, roles 0 to 3 | the term driver, through each host's agent | one term | the same driver, one process per role, each on its own host's card |
| Observer endpoint, role 4 | the term driver | one term | the same driver; an independent client context that follows certificates |
| Oracle service, one per validator and futures market | the service | until stopped | `tensor-oracle-svc` |
| Credit service, one per validator and futures market | the service (credit profiles only) | until stopped | `tensor-credit-svc` |

Each validator runs on its own host with one card. The first host runs validator 0 (the leader) of every market,
the observer, the service and the hub; hosts 2 to 4 run validators 1 to 3. `hosts.py` (in `service/`) turns one
hosts file into the roster (`--roster FILE`, the same file on every host) and starts each host's part over ssh;
[run-a-testnet.md](run-a-testnet.md) walks through it. Each host runs one validator per market, its own key holder
and an agent that starts that host's endpoints. The hub carries the run directory's signals (identities,
readiness, the term's end) between hosts; nothing on the validators' data path goes through it.

The service runs one pipeline per market. Each pipeline has its own term driver and its own four validator
endpoints, one on each host. The roster sets the relay settings
`TC_TERM_BRIDGE_RELAY=1` (the leader sends each body piece once and a follower forwards it), `TC_BRIDGE_TX_PER_PEER=1`
and a pacing cap `TC_BRIDGE_TX_PACE_MBPS`.

## 2. The GPU side

### 2.1 Modules

Each validator endpoint loads these modules into its CUDA context:

| Module (bundle file) | Built from | Role |
|---|---|---|
| `source-core-b-adjacent-3060.cubin` (ordering) | `core_b_term_bridge_selftest.cu` | Request intake, ranges, body distribution, votes, certificates, API replies, worm sections on votes; in VM-on builds the `WORM_TICK` that closes a range and the AMBA observations it signs |
| `sink-private-fast-commit-3060.cubin` (execution, "sink") | `core_b_live_sink.cu` | Executes committed ranges; state and receipt roots; result certificates; row proofs; checkpoints; exports; the worm view and guard; in VM-on builds (`TC_WORM_VM=1`) the Worm VM v2 bank ([worm.md](worm.md)); in transfer builds the transfer section |
| `receipt-clock.cubin` | `core_b_live_clock.cu` | Reads the card's `%globaltimer` for diagnostics |

The spot market's bundle builds the same sink with `TC_SPOT=1` (the spot rows and grid in place of the futures'
rows, no settlement, worm, credit line, oracle cash or transfer section). `pinned/build.sh` leaves the parallel
engine's switches out of it, so it matches on the walk (`parallel/walk.cuh`). Its ordering module is built as the
VM-on futures bundle's, without `TC_SPOT`: the ordering module executes no market
([markets.md](markets.md#the-ambausdc-spot-market)).

The key holder loads `key-holder-3060.cubin` (`key_holder.cu`) in its own context. The file names carry the name
of the card they were first measured on. They are historical.

The ordering module hands each committed range to the execution module through a mailbox in GPU memory. A
mapped host buffer of "execution notice" words wakes the driver's loop; those words are wake stamps, not data.

The execution drain is a cooperative launch: all its blocks must be resident at once, one per streaming
multiprocessor. The block count is set per role by `TC_TERM_LIVE_EXEC_BLOCKS_BY_ROLE` (production `48,64,64,64`:
role 0 first). Execution results do not depend on the block count; the count differs by role already, and all
validators must reach the same state root. A card with fewer multiprocessors than its role's count refuses to
start. The profile allows a smaller card to lower each count to no less than 32.

**Execution speed work.** The execution module's per-range work was cut without changing any result: SHA-256 on
packed words, the receipt, rolling, account and kept-authority trees hashed in 64-leaf tiles per thread block
(`core_b_window_tree_tiled.cuh`, `core_b_exec/authority_tiles.cuh`), the opening book check carried from one range
to the next (`core_b_checked_book.cuh: CheckedBookCache`), and fewer grid-wide barriers in admission and in the kept
state. The ordering module did not change. On every test workload each validator's final state root is the one the
earlier build reached.

Benchmark, not a measure of the production network's load or capacity: four validators with one RTX 4080 SUPER
each, all-Falcon orders sent by the C++ load client (`cb_term_api_body_bound.cc`) straight to the leader, 32
execution blocks on the leader and 64 on each follower. Median GPU execution time per range, across the four
validators:

| Workload | Before | After |
|---|---|---|
| About 140 orders a range | 1.49 to 1.61 ms | 1.07 to 1.17 ms |
| About 2,570 orders a range | 3.20 to 3.56 ms | 2.76 to 3.25 ms |

### 2.2 Network rings

Packets between validators, and between clients and the leader, cross a ring interface defined in
`wire_abi.h` (`TC_WIRE_ABI_VERSION 1`). The GPU side is `wire.cuh` (compiled under `-DTC_BRIDGE`). The host
side is `udp_bridge.cc`.

| Item | Value | Meaning |
|---|---|---|
| `TC_WIRE_RECORD_BYTES` | 1536 | One ring slot: a 16-byte header and up to 1520 frame bytes |
| Record header | `length u32, lane u16, pad u16, addr u32, port u16, pad u16` | Outbound: the destination the GPU chose. Inbound: the datagram's source as the socket reported it. Address and port in network byte order |
| Frame | Ethernet, IPv4 and UDP headers, then the payload | The GPU builds and parses the whole frame |
| `TC_WIRE_LANES` | 2 | Lane 0: the links between validators and clients. Lane 1: the checkpoint links |
| `TC_WIRE_PEERS` | 8 | Peer table entries: identities 0 to N-1 are validators, N the client |
| `TC_WIRE_IN_RINGS_MAX` | 16 | Inbound rings the attach block can describe |

Every ring size is an allocation, not a protocol limit.

**Outbound.** The GPU copies a frame into the next slot, writes the slot header, issues a system fence, then
advances its producer count. If the ring is full, the GPU keeps the frame and tries again; nothing is dropped.

**Inbound.** The host writes each received datagram into an inbound ring slot with its source address and
advances the ring's head. The GPU reads the slot, checks that the source is a registered peer at its registered
address and port, decodes the fragment, and checks the message identity. A datagram that fails is dropped and
counted (`control_rx_dropped`). Votes and certificates carry their own signatures and are checked where they
are used, so a dropped datagram costs only liveness.

**Open clients.** With `TC_OPEN_CLIENTS=1` (production), the leader takes API requests from any source address
and answers each at the address it came from. The leader's API socket binds to `TC_TERM_API_BIND_IPV4`
(default the loopback address).

### 2.3 GPUNetIO and the simulated NIC

GPUNetIO is NVIDIA's DOCA library that lets a GPU post work to a network card's queues directly. The design
goal is for the GPU to send and receive on the NIC with no host in the byte path.

What production does:

- **The packet path is the UDP bridge**, a host byte pipe (section 3.1). Card-to-card networking through
  GPUNetIO is deferred. Nothing in production programs a physical NIC from the GPU.
- **Production compiles without DOCA.** `gpunetio.cuh` wraps NVIDIA's DOCA 3.5.0098 device functions
  (`doca_gpunetio_dev_eth_txq.cuh`, `doca_gpunetio_dev_eth_rxq.cuh`) as the transport layer's packet queues.
  Neither production module uses those queues: the ordering module has its own endpoints on the bridge's rings
  (`bridge::put`, `bridge::peek`), and the execution module's actor has no transport endpoint. Both modules
  compile with `-DTC_GPUNETIO=0`, under which `peer_transport.cuh` includes `no_gpunetio.cuh` instead: shapes
  for the transport templates to parse, and functions that stop the build if anything calls them.
  `gpunetio.cuh` refuses to compile under that switch, so no DOCA header can enter a production module (see
  [building.md](building.md)).
- **The simulated GPU NIC is test code.** `nic.cuh` and `sim.cu` model a NIC in GPU memory: real DOCA send
  descriptors and doorbells, completion entries, receive credits, faults. They test the DOCA device calls
  without a physical NIC. They are not in either production cubin's include closure. Their scope and limits:
  the "NIC" registers are ordinary GPU allocations, there is no external DMA, and physical NIC behaviour, PCIe
  visibility and GPUDirect RDMA are not tested by it.

## 3. The host side

### 3.1 UDP bridge (`udp_bridge.cc`, built as `libudp-wire-clock-3060.so`)

The bridge is a shared library that the driver loads into each endpoint process. It moves whole records
between the GPU's rings and UDP sockets.

- It reads a record's own length, lane and address fields and nothing else. It parses no frame, verifies
  nothing, reorders nothing and drops nothing by content.
- It has no protocol timers and no caps. A full inbound ring leaves its socket unread, so the operating system
  drops, as Ethernet would. A full outbound ring is the GPU's to wait on.
- Receive striping (`TC_TERM_BRIDGE_RX_STRIPES`, 16 in the production environment): one inbound ring reads
  several sockets, each on its own port. The sending card picks the port of each datagram, so the socket buffers
  fill evenly.
- Receive copier (`TC_TERM_BRIDGE_RX_COPIER=1`): one thread drains sockets into pinned staging slots; another
  issues the host-to-device copies. A slow copy then does not stop the sockets being drained.
- A mapped receive ring (`rx_ring_abi.h`, `rx_ingest.cu`), in which the card pulls datagrams from pinned host
  memory itself, is built into the bundle but off in production (`TC_TERM_RX_MAPPED` unset).
- A test-only impairment layer (loss, delay, duplication, reordering, cut peers) exists only under
  `-DTC_BRIDGE_IMPAIR`, which no production build sets.
- Host idle (`udp_bridge/idle.inc`, `driver/host_idle.py`): the bridge's
  threads poll while their process moved anything within the last 10 ms (`TC_HOST_IDLE_SPIN_US`), as they always
  did; after that they sleep on their sockets and a wake descriptor that any activity in the process writes. The
  driver's service loop shares the same activity clock; its CUDA launch workers poll as before unless
  `TC_HOST_IDLE_WORKER=1` (they watch counters the card writes, which nothing notes). `TC_HOST_IDLE=0` keeps
  everything polling.

### 3.2 Vote file writer (`nodisk_vote.c`, built as `libnodisk-vote.so`)

Production runs with **no disk on the voting path** (`TC_TERM_NODISK=1`). Every validator, the leader included:

1. The card writes each vote record into a slot of a ring in pinned host memory, fences, and publishes a
   `written` counter. It has already acknowledged, signed and sent the vote. It never waits for the writer.
2. A background thread copies the slots in sequence order into a preallocated file, `vote-slots.bin`, with
   `RWF_DSYNC` writes and a readback. It publishes how far it got (`completed`), which is read only as a lag
   diagnostic. It looks for new records every 25 us while they arrive and, after 10 ms without one, less and less
   often, down to every millisecond.
3. The file is a ring of the same number of records. If the card laps a record before the thread copies it,
   that record is a gap in the file (header word 10, `gaps`), not a wait. A disk error is counted
   (`write_errors`, header word 13) and the writer goes on. Only a protocol fault (a sequence out of order, an
   impossible length) stops it.

The vote file is audit material. Nothing restarts from it: a validator's per-term secret dies with its
process (section 6).

`native_vote.c` (built as `libastra-tap1-ready-wal-64accbef.so`) is the older synchronous vote journal worker,
in which a vote waited for its record on disk. It is in the bundle but production disables it
(`TC_NATIVE_WAL_MASK=0`, `TC_TERM_LIVE_FLUSH_DURABLE_VOTE=0`), and the production profile refuses to start with
it on.

### 3.3 Body archive

Range bodies are acknowledged by the card from its own held, verified bytes (the "held ack"). Four background
writers (`TC_TERM_FUNDED_ARCHIVE_WORKERS=4`) archive the host's copy with `O_DSYNC` writes and readback. Nothing
on the path waits for them. Their memory is bounded by `TC_TERM_NODISK_ARCHIVE_BYTES` (4 GiB by default; the
profile accepts 256 MiB to 16 GiB). If the disk stalls past that bound, bodies are dropped from the archive, not
from the chain.

### 3.4 Key holders (`validator_keys.py`, `key_holder.cu`)

One key holder process runs per validator, beside that validator's card. It outlives every term.

At start (class `KeyHolder`):

1. It reads 48 seed bytes from `getrandom()` into locked pages (`mlock`, `MADV_DONTDUMP`; the process is not
   dumpable).
2. It generates the validator's **Falcon-512 root key on the host** with `falcon_det512_keygen` from the Falcon
   reference library (`falcon-reference.so`, loaded through `TRAFFIC_FALCON_LIB`). This library is the
   unmodified Algorand Falcon reference built as a shared object; [building.md](building.md) gives its exact
   source and build. It is in the production trust path: it makes every validator's root key.
3. It makes a separate 32-byte bridge secret from `getrandom()`.
4. With `--card N` (production), it moves both secrets into card N's memory, in a CUDA context it keeps for its
   whole life, and erases the host pages. It also makes the validator's SLH-DSA identity key on the card when the
   module has `tc_key_holder_slh_keygen`.
5. Every hot-key grant is computed on the card (`tc_key_holder_grant`). No hot key is computed on the host.

It answers on a Unix socket, `validator-<i>.sock`, in a directory of mode 0700, to processes of its own user
only, one JSON request per connection:

| Request | Answer |
|---|---|
| `{"op": "public"}` | The Falcon public key, the validator index, the holder's instance id |
| `{"op": "grant", "configuration": hex, "purposes": n}` | The hot public key and the Falcon signature over the grant statement for that term's configuration |
| `{"op": "bridge_public"}` | The bridge attester public key |
| `{"op": "issue", "configuration": hex, "purpose": "falcon" or "bridge"}` | The secret itself, to the term's driver, which copies it to its card and erases its own copy. Once per configuration and purpose, and only for a configuration this holder granted |

A second `issue` for one configuration is refused, so two processes never hold one validator's key for one
term. Keys are never written to disk. A holder that stops takes its keys with it; its next start is a new
identity (section 6.3).

## 4. Genesis

Each term has its own genesis, built by `genesis.py` before the term starts. Its output is a directory in the
layout the driver reads: `manifest.json`, `authority.bin`, the bootstrap body, and `opening-proof.bin`.

### 4.1 The network field and the chain id

A term's configuration has a 32-byte network field:

```
network = SHA-256( pad32("amoeba/dev-service/term/v2")
                 || market      u32 LE
                 || term        u64 LE
                 || previous    32 bytes (the previous term's genesis id; zeros for term 1)
                 || position    u64 LE (the previous term's last committed anchor; 0 for term 1)
                 || node        32 bytes (that anchor's node id; zeros for term 1)
                 || opening     32 bytes (the opening hash; zeros when there is none)
                 || nonce       32 bytes, term 1 only (the chain nonce from os.urandom) )
```

The genesis id binds this field, the account roots and the committee (see [consensus.md](consensus.md)). So
each term has its own genesis id, and each genesis commits to the term before it and to the state it opens
with. The **chain id** is the first term's genesis id. Requests sign the chain id, not the term's id. The random
chain nonce makes a chain restarted from nothing get a new chain id. The manifest format is
`amoeba-service-term/v6`.

### 4.2 The opening

Term 1 opens from default collateral. Term n+1 opens from the state term n's validators exported: every
account's collateral, net position and received and sent totals; the resting book with each order's position
and id; the position the chain continues from; every account's root cursor, session table and nonce windows;
the opened keys; the settlement record of a closed or settled market; in the credit profiles, the credit line
and the oracle totals; in transfer builds, the transfer section (the registry and the lanes); and on a VM-on market,
from its first VM-on term on, the Worm VM v2 bank. The spot market's opening carries its own rows (both assets and
their bridge counters) and its grid in place of collateral, positions and the settlement record. The execution
module loads it as it is. Resting orders keep their priority. A session
granted in an earlier term keeps trading. A request of an earlier term is refused by its carried nonce.

The opening hash covers all of the opening, so anyone with the manifest can check it. The exact word layout
is in `genesis.py` (`opening_hash`) and in [state-commitments.md](state-commitments.md).

### 4.3 Accounts and validators

- Production builds hold 100,000 account roots (`TC_TRAFFIC_ROOTS=100000`) and 131,072 sessions
  (`TC_TRAFFIC_SESSIONS=131072`).
- With `--open-from 1` (production), every slot from 1 on opens on the chain with its owner's key (`OPEN` and
  `KEY` requests). Slot 0 is the service's own account. Its root key is made once per chain from `os.urandom`;
  before the private half is dropped it signs `SERVICE_GRANTS` (4096) session grants of slot 0 to session keys
  that are dropped too. Slot 0 holds nothing; it exists so that each term's bootstrap range is never empty.
- With `--validator-keys DIR` (production), `genesis.py` asks each key holder for its Falcon public key and its
  hot-key grant for this term's configuration, and checks each grant. Nothing secret enters `genesis.py`.
- The committee's weights are set by `--weights`; the production profile requires `1,1,1,1`. The quorum is
  `total - (total - 1) // 3`, so 3 of 4.
- A term also binds the next validator set: each term-end statement names it, and the next genesis must use it.

`--test-recipe-validators` and `--test-recipe-roots` build test genesis files from public recipes. The
production profile refuses both.

### 4.4 The market's terms

A chain's first term fixes the market's economic terms `[lo value, value per tick, k]` (default
`TERMS = [0, 200000, 2000]`). Every later term carries them in its opening. See [markets.md](markets.md).

The spot market has no terms: its terms stay zero. Its opening's economics are the grid `[lo, step, LOT]` and, for
each account, its USDC and AMBA and both assets' received and sent totals (`core_b_live_sink/init.cuh`;
`spot_state.py`). The opening refuses a grid no market can hold, or either asset's total above 2^62. A new spot
chain's first grid comes from `--spot-centre` (a price in USDC per AMBA, the step about 0.1% of it, the price on tick
512: `spot_state.py: initial_grid`). Every later term opens on the grid its previous term's end rolled (section 5.3).

## 5. Terms and rollover

### 5.1 Starting a term (`Chain.start_term`)

1. Build the genesis directory (`corpus_for`). Check that its opening hash equals the export hash the previous
   term's validators signed, and that its committee is the next validator set they signed.
2. Write `opening-proof.bin`: the previous term's term-end statement, which each execution module checks against
   what it loads before it executes anything.
3. Start the term driver in a new process group, with an environment built only from the profile and its
   overlays. Nothing `TC_`, `CUDA_` or `PYTHON` from the service's own environment reaches the endpoints.
4. Wait for the leader's public file and five `ready-*` files (`--start-timeout`, default 240 s).
5. Send the bootstrap range: the session grants that range 0 holds.
6. Mark the term open.

A validator whose key holder no longer holds the key the previous term named sits the term out
(`TC_TERM_ABSENT`): no process of it runs. The term runs if the others reach the quorum.

### 5.2 During a term: the range ring

With `TC_TERM_RANGE_RING=129` (production) the card reuses its 129 range slots, so a term never runs out of
ranges. The leader closes a range after `TC_TERM_RANGE_CLOSE_WAIT_US=2000` microseconds with at least
`TC_TERM_RANGE_CLOSE_MIN_ROWS=1` row, or when it is full. When the open range has no room yet, the leader answers
`TC/api-busy/v1` and the client sends again.

A term ends only on:

- an operator rollover (`POST /v1/l1/admin/rollover` on the admin socket),
- a stop or a restart of the service,
- a failure (an endpoint exits),
- a rejoin: a validator that sat the term out has its key holder back, and the next set names it.

### 5.3 Ending a term (`Chain.end_term`)

1. Stop sending; wait for outstanding replies.
2. Ask the leader to close (`end-position` file). The leader's card ends at its own cursor and its driver writes
   the end (position, ranges in use) to `end-chain.json`. The followers cut their ranges at that end, so all
   validators agree on it.
3. Finish reply repairs (`terminal`, with `--end-repair-grace` for other clients when clients are open).
4. Each validator's card signs the term-end statement and exports its committed state (`state-{v}.bin`,
   `state-{v}.json`). Processes still running after `--end-timeout` (default 60 s) are stopped; on `SIGTERM`
   each validator executes what it has committed and writes a stop export. The statement signs the next opening's
   hash. On the spot market that opening has the grid rolled from the term's fills, and the resting orders that the
   rolled grid still holds (`core_b_spot.cuh: roll, opening_market`;
   [markets.md](markets.md#the-grid-at-a-term-end)). In transfer builds, when the service runs an approved successor
   registry (`--market-transfer`), the statement signs an opening on it (`core_b_transfer_activation.cuh`).
5. `chain_state` and `recovery_verdict` (`service_state.py`) choose the next opening:

| Verdict | Condition | Result |
|---|---|---|
| `agreed` | All four exports are identical | The next term opens from them |
| `recovered` | Validators holding a quorum by weight exported identical states at one position; the highest such position is taken | The next term opens from it. No range past it can have been certified, since a certificate needs a quorum that executed it |
| `mismatch` | Two exports differ at the same position, or an export is damaged | The market halts |
| `lost` | No position has identical exports from a quorum | The market halts |

A halted market opens no further term until an operator acts. The API keeps serving it, with the reason in
`/v1/l1/status`.

## 6. Durability, checkpoints and restart

### 6.1 What is written to disk

| File | Writer | Purpose |
|---|---|---|
| `vote-slots.bin` | vote file writer (3.2) | Audit of the votes a validator sent |
| Body archive | four archive writers (3.3) | The range bodies, as received |
| `checkpoints/r{ranges}/` | each validator's driver (6.2) | Recovery after the term's own exports are lost |
| `state-{v}.bin`, `state-{v}.json` | each validator's driver at the term's end | The next term's opening |
| `ledger.jsonl` | the service | The gateway's own record of each applied request; used to rebuild its view after a restart |
| `end.json` | the service | The chosen end of a term, the opening it hands on, the term-end link |

None of these is read before a vote.

### 6.2 Background checkpoints

Every `TC_TERM_CHECKPOINT_S` seconds (10 in the production bundle; 0 disables them), each validator's driver
(`cb_live_term_gpu.Checkpointer`) writes its committed state after some executed range r, and the result
certificate of range r - 1 as it holds it, into `checkpoints/r{ranges:012d}/`. The card copies its committed
state into a snapshot; the driver copies the snapshot to host memory and writes it raw. Every file is synced and
renamed into place, and the directory synced. Each validator keeps its newest two (`CHECKPOINT_KEEP = 2`).

`checkpoint_verdict` picks the newest checkpoint that a quorum certified: it lays each raw checkpoint out on the
host (`checkpoint_export.py`), recomputes its state root from its words, and accepts a copy only when a verified
result certificate names exactly its position, node and state root. `service.py --recover-checkpoint` opens the
next term from it. This is a manual fallback for losing the term's own exports (for example, a whole-host power
loss). Decisions served as final after that checkpoint are lost.

### 6.3 Restart

There is no mid-term restart of a validator. A validator's per-term secret is issued once to that term's
driver and lives only on its card. If an endpoint process dies, the term fails: the service stops the term's
process group, takes the survivors' stop exports, and opens the next term from the verdict above. The validator
votes again in the next term with a new hot key granted by the same Falcon root.

If a key holder stops, its keys are gone. Its next start is a new Falcon root key and a new bridge key. The
validator sits out the next term (its key is not the one the previous term named) and rejoins at the term after,
once a term-end statement names its new key. The service ends the current term early for that (`rejoin-rollover`).

If the service itself restarts (`resume_point`), it stops any term it left running, takes that term's end from
the validators' exports (or rebuilds its view from its ledger and the exports), and continues with the next term.
A term end without term-end statements cannot be continued as the same chain; the service halts unless started
with `--reanchor-chain`, which opens a new chain from that state.

## 7. The service loop

`service.py` is one process. Its parts:

- **Supervisor**, one per market (`Chain.supervise`): `resume_point`, then repeatedly `start_term`, wait for a
  rollover, failure or rejoin, `end_term`. After a failure it waits `--restart-pause` (default 5 s).
- **Gateway**, one per market (`Chain`): frames requests as `TC/api-order/v1` datagrams and sends them to the
  leader; takes compact replies (`TC/api-result/v2`) and repairs lost ones (`TC/api-repair/v1`). A reply counts as
  committed only with its range's result certificate (`TC/api-cert/v1`), checked against the hot keys the term's
  genesis grants, and, with row proofs, only when its proof (`TC/api-proof/v1`) hashes to that certificate's
  receipt root (`row_proofs.verify_row`). In production (`--no-legacy-signing`) it signs for no account: requests
  arrive already signed through `POST /v1/l1/submit`.
- **Reader**: replays every applied request in chain order with an independent book (`oracle.py`, class
  `Book`; `SpotBook` for the spot market, through `service_spot.py`); its outcome must equal the chain's reply.
- **HTTP API** on `--http` (default the loopback address, port 4500) and an admin socket on `--admin-http` (default the same host,
  port + 1000).
- **Oracle and credit gateways** (`oracle_gateway.py`, `credit_gateway.py`): start one service per validator,
  hand their outputs to the chain as ordinary requests, and keep each validator's ring file for its driver to
  post into its card's import ring (`TC_TERM_ORACLE_RING`, `TC_TERM_CREDIT_RING`; the oracle mark's rows,
  `mark_feed.py`, in `TC_TERM_MARK_RING`). See [oracle.md](oracle.md).
- **House worm** (`house_worm.py`, class `OnChain`): configures worm slot 0 for each term and registers the rows
  the home validator sealed, for the reader's replay. See [worm.md](worm.md).
- **Worm VM v2** (VM-on markets): `--set TC_TERM_WORM_VM_OPEN=funds;allocations;units;margin_bps[;params]` gives
  every validator the spec of the fresh bank it opens at the market's first VM-on term; later terms carry the bank
  in their opening. The gateway's view of the bank (`service_market.py: WormVm`) starts from the same opening and
  follows the replies. See [worm.md](worm.md).
- **Shared USDC** (`shared_usdc.py`): relays transfer debits to their credits and serves `/v1/l1/usdc/...`
  ([bridge.md](bridge.md), section 8).

A spot market gets no oracle, credit pool, mark feed or house worm: the service gives its validators no oracle,
credit or mark ring and drops `TC_TERM_WORM_VM_OPEN` from its environment (`service.py: market_environment`).

The flags that shape the set of markets:

| Flag | Meaning |
|---|---|
| `--market SYMBOL=ID:BUNDLE:DEVICES:PORT` | One market, repeated for each; its bundle, its validators' cards and its client port. A symbol `PRODUCT-YYQn` is one quarter's contract (`market_name`); `:spot` after the port makes it a spot market on its own bundle. Every symbol and id once |
| `--spot-centre [SYMBOL=]USDC_PER_AMBA` | A new spot chain's first grid centre; required for one, read by its first term only |
| `--market-transfer GROUP` | The validator-approved transfer registry. Markets join it at a term end; a registry that upgrades the running one is taken at each market's next term end |
| `--transfer-bundle DIR` | The futures bundle built with `TC_MARKET_TRANSFER=1`, which runs every term with the transfer section |
| `--spot-transfer-bundle DIR` | The same for the spot market. The spot build refuses `TC_MARKET_TRANSFER`, so production runs the spot market held instead |
| `--transfer-hold SYMBOL` | With `--market-transfer`: the market stays on the base format, outside the registry (held) |
| `--market-set ID:KEY=VALUE` | One market's host-side setting after `--set`; only `TC_TERM_LIVE_POLL_SLEEP_US` (0 to 500), the driver's polling sleep, for a market that cannot trade yet or trades little |

With a named profile (`--profile production`), the service first runs `--check-profile`: it refuses to start
if the bundle's marker, its `SHA256SUMS`, its build switches, the environment or the service flags differ from
the profile. A transfer bundle is checked against the profile's transfer half (`P-transfer.json`) and a spot
market's bundle against its spot half (`P-spot.json`). Section 2 of [building.md](building.md) describes the marker.

The start script runs the service in a loop: it restarts it 5 seconds after it exits. It starts the key holders
first and leaves them running when it stops the service.

## 8. Limits of this runtime

- One market's validators share no process, but one host can carry several markets' validators.
- The host clock stands in for each validator's own clock. There is no agreed clock.
- There is no in-term leader change. A lost leader ends the term.
- Followers ask again for lost bodies and certificates, but a follower that falls far behind is not guaranteed
  to catch up within the term. A validator process that dies ends the term (section 6.3).
- The vote file and the body archive are audit material. There is no public tool yet that replays them.
