# Run your own testnet

This guide builds the Amoeba L1 validator software and starts a private test network of four validators, each on
its own machine with its own GPU. That is the network's real shape: every validator runs on a separate host, with
its own card and its own key holder, and the four talk to each other over UDP. You end up with one market, a gateway
you can send orders to, and test money in every test account. Nothing here touches the public network or real
money.

Paths are relative to the repository root. The details behind each step are in [building.md](building.md) and
[runtime.md](runtime.md) (section 1 covers validators on separate hosts).

## 1. What you need

**Four machines, one validator each.** Machine 1 runs validator 0 (the leader). It also runs the gateway
(`service.py`) and the hub that coordinates the other three. Machines 2, 3 and 4 run validators 1, 2 and 3.

On every machine:

- **Linux on x86-64.**
- **One NVIDIA GPU of the Ada Lovelace class (`sm_89`)**, such as the RTX 4080 or 4090.
- **An NVIDIA driver that supports CUDA 12.9.** The kernels are compiled with the CUDA 12.9 toolkit, which
  `scripts/install-cuda.sh` fetches on machine 1 (step 3). You do not need a system CUDA install or NVIDIA DOCA.
- **Python 3.10 or newer**, with the `cryptography` package (`pip install cryptography`). The service and the
  driver use nothing else outside the standard library.
- **rsync**, and **the same working folder on every machine**, for example `/opt/l1`. The tools below copy the
  bundle there and expect it at the same path everywhere.

On machine 1 only:

- **gcc, g++ and the OpenSSL development headers** (for example `build-essential libssl-dev` on Ubuntu), to build.
- **Docker** (or podman), only to build the Falcon library in step 3.
- **Rust** (stable, with `cargo`), only for the optional oracle service.
- **ssh to the other three machines without a password prompt** (a key in `ssh-agent` or `~/.ssh/config`). Machine
  1 starts and stops each machine's part over ssh.

The network:

- Each machine must reach the other three over **UDP** at the address you give it in step 5. Step 5 prints the
  ports each machine uses, so you can open them in your firewall. Machines behind NAT work too; the hosts file
  says how ports are published (`mapped=`).

## 2. Run the GPU-free checks first

These need no GPU and no build. They check the wire formats and the matching and settlement rules against
independent Python models ([building.md](building.md), section 6.2):

```bash
python3 tests/state_vectors.py
python3 tests/settlement_vectors.py
python3 tests/collateral_vectors.py
```

Each prints its cases and exits 0.

## 3. Install the toolkit and build the Falcon library (machine 1)

Pick the working folder. It must have the same path on all four machines.

```bash
L1=/opt/l1
mkdir -p "$L1/ref"

export TENSOR_CUDA_HOME=$HOME/cuda-12.9
scripts/install-cuda.sh "$TENSOR_CUDA_HOME"          # checks each NVIDIA archive against its published SHA-256

scripts/build-falcon-reference.sh "$L1/ref/falcon-reference.so"
export TRAFFIC_FALCON_LIB=$L1/ref/falcon-reference.so
```

The Falcon library is the pinned upstream reference, built in a container. The script refuses any result whose
hash differs from the production library's. The key holders use it to make each validator's Falcon key, and the
service uses it to check Falcon signatures. The key holders look for it at `$L1/ref/falcon-reference.so`.

## 4. Build a bundle (machine 1)

A *bundle* is one folder with the compiled GPU modules, the host libraries, the Python driver and a list of
hashes. All four validators run the same bundle. Build it with the production profile:

```bash
export TC_CUDA_ARCH=sm_89                 # the cards' architecture (the default, sm_86, is the older reference)
export PINNED_SPLIT_COMPILE=4             # optional: lets nvcc use 4 threads per module
tests/testnet/cb/service/build-production.sh "$L1/bundle" "$(git rev-parse HEAD)" production
```

The arguments are the new output folder (it must not exist), a free-text source label and the profile name. The
script ignores any other build switches in your environment; the profile (`profiles/production.json`) sets them
all. The modules are large, so expect the build to take a while. It needs no GPU.

At the end it writes `$L1/bundle/production.json` (the marker) and checks every file against
`$L1/bundle/SHA256SUMS`.

## 5. Start the testnet

Everything in this step runs on machine 1. `hosts.py` reaches the other machines over ssh.

**Describe the four machines.** One plain-text hosts file lists them in validator order: the first line is machine
1 (validator 0, the leader).

```bash
HOSTS=$L1/hosts
HT=$PWD/tests/testnet/cb/service/hosts.py
cat > "$HOSTS" <<EOF
dir=$L1
markets=RAMX
host v0 ssh=local             advertise=192.0.2.11 ports=41000
host v1 ssh=ubuntu@192.0.2.12  advertise=192.0.2.12 ports=41000
host v2 ssh=ubuntu@192.0.2.13  advertise=192.0.2.13 ports=41000
host v3 ssh=ubuntu@192.0.2.14  advertise=192.0.2.14 ports=41000
EOF
```

| Field | Meaning |
|---|---|
| `dir=` | The working folder, the same path on every machine |
| `markets=` | The markets to run; one is enough for a testnet |
| `host NAME` | A short name for the machine |
| `ssh=` | How machine 1 reaches it: `local` for machine 1 itself, else an ssh destination (`user@address`, `user@address:port` or an alias from `~/.ssh/config`) |
| `advertise=` | The address the other machines send to (the example uses documentation addresses: put your machines' own) |
| `ports=` | The machine's first UDP port. Machines behind one public address need ranges that do not overlap |
| `card=` | Optional: which GPU on that machine (default 0) |
| `mapped=` | Optional, behind NAT: the published port of each port from `ports=` on, comma-separated |

The full format is in the comment at the top of `tests/testnet/cb/service/hosts.py`.

**See which ports each machine uses**, and let the other machines reach them over UDP:

```bash
python3 -B $HT plan "$HOSTS"
```

It prints one JSON line per machine with its published ports. Machine 1's list includes the hub's port.

**Make the control key and copy the bundle.** The hub and the agents sign every control message with a shared key
(a file of mode 0600 that is never sent over the network or printed). `key` makes it on machine 1 and copies it to
the others through ssh. `sync` copies the bundle and the Falcon library to the same paths on the other machines.

```bash
python3 -B $HT key "$HOSTS"
python3 -B $HT sync "$HOSTS" "$L1/bundle" "$L1/ref"
```

**Start every machine's part.** `up` writes the roster (the ports and cards of every endpoint, built from the
hosts file) to `$L1/roster.json` on each machine, then starts on each machine its key holder and its agent, and on
machine 1 also the hub.

```bash
python3 -B $HT up "$HOSTS" --bundle "$L1/bundle" --holders
python3 -B $HT status "$HOSTS"        # every machine: agent, holder (and hub on machine 1) all true
```

A key holder is a long-lived process per validator. It makes that validator's keys from fresh randomness, moves
them onto that machine's card and never writes them to disk ([keys-and-identity.md](keys-and-identity.md)). The
agent starts that machine's validator process when a term begins. The hub carries setup messages between the
machines; nothing on the validators' data path goes through it.

**Start the service** on machine 1. `service.py` is the gateway. It writes each term's genesis, has the agents start
the term's validator processes, relays requests to the leader and checks every reply it gets back.

```bash
cd tests/testnet/cb/service

# The production profile's run-time settings, passed as --set KEY=VALUE.
PROFILE_SET=()
while IFS= read -r kv; do PROFILE_SET+=(--set "$kv"); done < <(python3 -I - profiles/production.json <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
env = {k: r['value'] for k, r in p['switches'].items() if r['decision'] in ('keep', 'off')}
env.update(p['environment'])
print('\n'.join(f'{k}={v}' for k, v in sorted(env.items())))
PY
)

nohup python3 -B service.py --state-dir "$L1/state" --http 127.0.0.1:4500 \
  --roster "$L1/roster.json" --validator-keys "$L1/validator-keys-proxy" --weights 1,1,1,1 \
  --market "RAMX=1:$L1/bundle:0,0,0,0:9311" \
  --accounts 100000 --open-from 1000 --range-ring 129 --start-timeout 900 \
  --test-recipe-roots --legacy-signing \
  "${PROFILE_SET[@]}" --set TC_TERM_LIVE_CLIENT_DEVICE=0 >> "$L1/service.log" 2>&1 &
echo $! > "$L1/service.pid"
```

What the flags mean:

| Flag | Meaning |
|---|---|
| `--roster FILE` | The four machines' layout, written by `hosts.py up`. Each validator runs on its own machine |
| `--validator-keys DIR` | Take validator keys from the four key holders. The hub's proxy in this folder reaches the holders on the other machines for their public keys and grants; private keys never leave a machine |
| `--market RAMX=1:BUNDLE:0,0,0,0:9311` | Market symbol and id, the bundle, and the leader's port. With a roster each validator uses its own machine's card (`card=` in the hosts file); the device list must still name four |
| `--weights 1,1,1,1` | Equal votes: any three of four validators decide, so one machine may fail |
| `--accounts 100000` | Account slots; the production bundle is built for 100,000 |
| `--range-ring 129` | Reuse 129 range slots, so a term runs until you stop it or roll it over |
| `--start-timeout 900` | Seconds to wait for a term to open. A 100,000-account term takes minutes to start |
| `--test-recipe-roots`, `--open-from 1000` | **Test only.** Accounts 1 to 999 get keys from a public recipe, so the gateway and the test clients can sign for them. Slots from 1000 on are opened on the chain, as in production |
| `--legacy-signing` | **Test only.** The gateway signs orders for recipe accounts, so you can trade with plain HTTP calls. Production uses `--no-legacy-signing`: every request arrives signed by its owner |
| `--set TC_TERM_LIVE_CLIENT_DEVICE=0` | The observer (the service's independent client endpoint) shares machine 1's only card |

Without `--backed`, this test chain is not tied to Solana: every account starts term 1 with test collateral
covering 1,000 lots at any price. That is how money exists on this testnet (section 6 says how the bridge fits).

The service logs JSON lines to `$L1/service.log`. Wait until the term is open:

```bash
until curl -s 127.0.0.1:4500/v1/l1/status | python3 -c 'import json,sys; sys.exit(not json.load(sys.stdin)["termOpen"])'; do sleep 5; done
```

**Optional: the oracle.** With a roster, each validator's oracle service runs beside it on its own machine, so the
binary must be at the same path everywhere:

```bash
(cd ../../../../model && cargo build --locked --release --bin tensor-oracle-svc)
mkdir -p "$L1/bin" && cp ../../../../model/target/release/tensor-oracle-svc "$L1/bin/"
python3 -B $HT sync "$HOSTS" "$L1/bin"
# then add to the service.py command:
#   --oracle "$L1/oracle" --oracle-service "$L1/bin/tensor-oracle-svc"
# and, to reach the expiry in minutes instead of months, a test clock:
#   --oracle-test 480:4000      (expiry in 480 s, clock 4000 times faster)
```

See [oracle.md](oracle.md). The house worm (`--house-worm ACCOUNT --house-worm-chain --worm-lib --worm-model`) is
also optional; see [worm.md](worm.md).

## 6. Use it

The HTTP API is on machine 1 at `127.0.0.1:4500`. Admin routes are on a separate socket, the HTTP port plus 1000
(`127.0.0.1:5500`). Amounts are in USDC base units (1 USDC = 1,000,000). Prices are ticks from 0 to 1023.

```bash
API=127.0.0.1:4500; ADMIN=127.0.0.1:5500
# An account for a name (test recipe accounts only). The reply names it, e.g. {"account": "l1-account-0"}.
# It already holds the genesis test collateral.
curl -s -XPOST $API/v1/l1/account -d '{"owner": "alice"}'
# A limit order: buy 5 lots at tick 500.
curl -s -XPOST $API/v1/l1/orders -d '{"owner": "alice", "market": "RAMX", "side": "buy", "price": 500, "lots": 5}'
# Read back.
curl -s $API/v1/l1/status            # terms, markets, recent events
curl -s $API/v1/markets              # all markets
curl -s $API/v1/markets/RAMX/book    # resting orders
curl -s $API/v1/markets/RAMX/trades
curl -s $API/v1/accounts/l1-account-0 # the account's collateral and positions (use the id from above)
```

**Clients that skip the gateway.** `l1_client.py` and `load_client.py` (in `tests/testnet/cb/service/`) send
signed requests straight to the leader over UDP and check each reply's certificate. They sign with the public
recipe keys, so they work only with `--test-recipe-roots` and only for accounts below `--open-from`. Run them on
machine 1. They read the leader's port, the chain id and the validators' keys from a term folder:

```bash
# An account through the gateway, as above (say the reply is l1-account-1).
curl -s -XPOST $API/v1/l1/account -d '{"owner": "bob"}'
# Then trade from your own socket: grant the account's test session and send a limit order.
T=$L1/state/markets/RAMX/terms/00001
python3 -B l1_client.py --term-dir "$T" --test-grant --test-trade 1:1:0:500:5   # ACCOUNT:NONCE:SIDE:PRICE:QTY, side 0 buy
python3 -B load_client.py --help                                                  # the load generator's options
```

Each prints one JSON line. `--test-grant` works only on an account whose session has not been granted yet, so
do not also place orders for `bob` through the gateway. Use the newest term folder after a rollover or restart.

**The bridge.** A production chain is backed (`--backed`): no money exists at genesis, and every unit comes in
from Solana through the bridge. Each validator reads Solana itself, through its own RPC endpoint, and signs what
it saw ([bridge.md](bridge.md)). On separate machines that needs a Solana cluster all four validators can reach,
such as devnet with the bridge programs deployed (`--bridge devnet:CONFIG --bridge-mode validators`). The test
stand-in for Solana (`--bridge fake:FILE`) is a JSON file, so it works only when every validator reads the same
file, which separate machines do not. New account slots from `--open-from` on open only with a deposit behind
them, so on this testnet use the recipe accounts below it.

## 7. Stop, restart and where state lives

**Stop the service** (on machine 1): `kill $(cat "$L1/service.pid")`. On SIGTERM the service ends the term cleanly
and every validator exports its state.

**Stop the machines' parts:** `python3 -B $HT down "$HOSTS"` stops every agent and the hub. Add `--holders` to stop
the key holders as well.

**Restart:** run the same `service.py` command with the same `--state-dir`. The service opens the next term from
the last term's end ([runtime.md](runtime.md), section 6.3). Leave the key holders running. A key holder's keys
exist only in its memory: if you restart one, its validator gets a new identity, sits out one term and rejoins
after it. If you stopped the agents, start them again first with the same `hosts.py up` command; it leaves what
is still running alone. To start over completely, stop everything and use a new state folder.

**Recover from checkpoints** after a crash: each validator writes its checkpoints on its own machine.
`python3 -B $HT pull-checkpoints "$HOSTS" "$L1/state"` copies them into the term folders on machine 1, before you
start the service with `--recover-checkpoint`.

**Roll over to a new term** without stopping: `curl -s -XPOST $ADMIN/v1/l1/admin/rollover -d '{}'`.

| Where | Path | Contents |
|---|---|---|
| Machine 1 | `$L1/state/markets/RAMX/terms/NNNNN/` | One folder per term: its genesis, the validators' run files, their exports and end statements |
| Machine 1 | `$L1/state/key-cache/` | Test recipe keys the gateway derived (test keys, never production ones) |
| Machine 1 | `$L1/service.log`, `$L1/mh-hub.log` | The service's and the hub's logs, one JSON event per line |
| Every machine | `$L1/roster.json`, `$L1/control.key` | The layout and the control key (mode 0600) |
| Every machine | `$L1/mh-agent/` | The agent's runs: that validator's working files and checkpoints |
| Every machine | `$L1/validator-keys/`, `$L1/key-holders.log`, `$L1/mh-agent.log` | The key holder's socket (no keys) and the logs |

No validator key is written anywhere: only public keys appear in the state.

## 8. How production differs

Production has the same shape: four validators, each on its own machine with one card and its own key holder,
started through `hosts.py` and a roster. `start.sh` with `L1SVC_ROSTER` runs the service in a restart loop on
machine 1. On top of this guide, production runs with `--profile production`, which refuses to start on any flag,
bundle or switch the profile does not allow. Accounts open on the chain (no recipe roots) and every request is
signed by its owner (`--no-legacy-signing`, through `POST /v1/l1/submit`). The chain is backed, and the bridge
watches real Solana, each validator through a different RPC provider ([bridge.md](bridge.md)). Several markets
share the same four machines (`markets=RAMX,NANDX,BATX`), one validator of each per machine. The oracle services
and the house worm run beside the validators ([oracle.md](oracle.md), [worm.md](worm.md)). Known gaps, including
the reproducibility of the bundle, are in [open-questions.md](open-questions.md) and [building.md](building.md),
section 5.

## Status of this guide

This guide has not yet been run end to end from a fresh public checkout. What has been checked:

- `hosts.py`, the roster it writes and the agent, hub and key holder it starts are the tools the project's own
  four-machine deployments use;
- `hosts.py plan` and `hosts.py roster` accept the example hosts file above;
- every `service.py` and `validator_keys.py` flag used here exists in their argument parsers (read, not run);
- `service.py --help`, `validator_keys.py serve --help`, `l1_client.py --help` and `load_client.py --help` run;
- `build-production.sh` parses (`bash -n`), and its arguments are as described;
- the three GPU-free checks in step 2 pass;
- the HTTP routes and request fields in step 6 are the ones `service.py` serves (read, not run).

The exact service invocation (unbacked, with recipe roots and gateway signing, on the production bundle across
four machines) and the optional oracle in this layout have not been run from this guide. Please report what does
not work.
