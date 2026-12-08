# Amoeba L1

Amoeba L1 is a validator network for capped futures markets: each contract trades on an order book between a floor
and a cap, every position is fully collateralized, and it settles on an oracle value at expiry. The protocol runs on
GPUs: each validator's card checks signatures, orders requests, votes, matches orders, settles and computes state
roots, while the host CPU only starts programs, moves bytes and writes copies to disk. Cash is USDC held one to one
in a vault on Solana, and a bridge moves it between Solana and the L1.

This repository is the code that runs in production, published so that anyone can read it, rebuild the production
bundle and check it against what the validators run.

## Start here

1. [docs/overview.md](docs/overview.md): what the system is, the terms used everywhere, and what is built
2. [docs/consensus.md](docs/consensus.md): how the four validators agree on the order of requests
3. [docs/code-map.md](docs/code-map.md): where each part lives in the code, and what to search for first
4. [docs/run-a-testnet.md](docs/run-a-testnet.md): four validators on four machines, one GPU each: your own testnet
5. [docs/building.md](docs/building.md): the toolchain, the build chain, and how the code is tested

Most of the code is CUDA (the protocol, on the card), Python (the host driver and the service) and Rust (the oracle
and credit services, the reference model, the Solana programs). The code was developed under the name "Tensor
Chain", so many identifiers still say `tensor` or `tc_`.

## Layout: where things are

The production code lives under `tests/testnet/cb/`. The path is historical: it is the pinned production build, and
the files there with `tests/`, `core_b_`, `_fixture` or `_selftest` in their names run in production.

| Folder | Contents |
|---|---|
| `docs/` | The documentation (below) |
| `tests/testnet/cb/pinned/` | The production GPU code, as two modules with their own copies of shared headers: `ordering/` (ingress, ranges, votes, certificates) and `sink/` (execution, state roots, receipts); the host programs (`host/`: UDP bridge, vote writer); the bundle's driver, profile and runner (`bundle/`); and `build.sh` |
| `tests/testnet/cb/service/` | The service (`service.py`: gateway, term supervisor, HTTP API), genesis, the bridge and oracle gateways, clients, the production build script and profiles (`profiles/`) |
| `tests/testnet/cb/traffic/` | Python shared by the service and the driver, and the arrival profile the build reads |
| `tests/testnet/cb/harden/` | `build-sparse-arrival.sh`, the middle step of the build chain |
| `model/` | The oracle and credit services (Rust) and the CPU reference model of the market rules |
| `heads/` | The oracle's shared integer arithmetic, and `docs/lta-spec.md`, the brief its channel layer implements |
| `crates/` | `tensor-slh` (SLH-DSA signer), `tensor-worm-vm` (Worm VM reference), `tensor-view` (read-only history reader), `tensor-gpu/kernels/worm_vm/` (Worm VM CUDA reference) |
| `worm/`, `worm_vm_sdk/` | The house market maker's model runtime, and the Worm VM SDK |
| `bridge/` | The Solana programs (`programs/`), their LiteSVM tests (`integration/`) and build scripts (`scripts/`) |
| `tests/` | Test vectors, reference models, Lean proofs, and the key setup the vectors share with the GPU suites |
| `scripts/` | The CUDA installer, the Falcon reference build, crypto import scripts, build helpers, the SBF build wrapper |

## Building

[docs/building.md](docs/building.md) describes the toolchain and the build chain. The production bundle is built by

```
tests/testnet/cb/service/build-production.sh OUT [SOURCE_LABEL] [PROFILE]
```

which runs `tests/testnet/cb/harden/build-sparse-arrival.sh` and then `tests/testnet/cb/pinned/build.sh`. It needs
the pinned CUDA compiler (`scripts/install-cuda.sh`) and a C/C++ compiler, but no GPU.

## Status and limits

The network runs four validators with fixed, equal weights and one fixed leader per term; outside validators,
in-term leader change and a public replay verifier are not built yet. [docs/overview.md](docs/overview.md) has the
table of what is implemented, designed or absent, and [docs/open-questions.md](docs/open-questions.md) lists the
product and protocol questions that are still open.

## Licence and security

Licensed under the Apache License 2.0 ([LICENSE](LICENSE)); third-party code is listed in [NOTICE](NOTICE).
To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Documentation

- [overview.md](docs/overview.md): Amoeba L1: overview
- [consensus.md](docs/consensus.md): Agreement (consensus)
- [code-map.md](docs/code-map.md): Code map: where to read first
- [run-a-testnet.md](docs/run-a-testnet.md): Run your own testnet
- [building.md](docs/building.md): Building and testing
- [bridge.md](docs/bridge.md): The bridge between the L1 and Solana
- [keys-and-identity.md](docs/keys-and-identity.md): Keys and identity
- [markets.md](docs/markets.md): Market rules
- [open-questions.md](docs/open-questions.md): Open questions
- [oracle.md](docs/oracle.md): The oracle on the L1
- [receipts.md](docs/receipts.md): Receipts: what a client gets back
- [runtime.md](docs/runtime.md): Runtime: how a validator runs
- [state-commitments.md](docs/state-commitments.md): State and its commitments
- [transactions.md](docs/transactions.md): Transactions and wire formats
- [worm.md](docs/worm.md): The worm: maker slots
