# Building and testing

This document says how the production bundle is built today, what is in it, how a running service checks it,
where the build is not yet reproducible, and how the code is tested. It describes the build as it is, including
its rough edges. Making it reproducible from a public checkout is planned work (section 5).

## 1. Toolchain

| Tool | Version | How it is obtained | How it is checked |
|---|---|---|---|
| CUDA compiler (`nvcc`, `ptxas`) | 12.9.86 | `install-cuda.sh` unpacks NVIDIA's redistributable archives `cuda_nvcc` 12.9.86, `cuda_cudart` 12.9.79 and `cuda_cccl` 12.9.27 into one folder. No system package, driver or GPU is needed | Each archive against the SHA-256 that NVIDIA publishes in `redistrib_12.9.2.json`. `build.sh` refuses any `nvcc` whose version is not `V12.9.86` unless `PINNED_ANY_CUDA=1` |
| C and C++ compilers | Not pinned (see section 5) | `gcc`, `g++` and `c++` from `PATH` | None. The pinned reference image was built with GCC 11.4.0 on Ubuntu 22.04 |
| OpenSSL development headers | 3.0 | System package | None. The load client links `-lcrypto` |
| Python | 3.10 or newer | System | None. The build and the driver use the standard library only |

The build does not use NVIDIA DOCA. Production sends its packets through a host UDP bridge, so both device
modules compile with `-DTC_GPUNETIO=0`: the transport layer then includes `net/no_gpunetio.cuh` instead of the
GPUNetIO queues in `net/gpunetio.cuh`, and no DOCA header is reached ([runtime.md](runtime.md), section 2.3). No
DOCA package is downloaded, installed or checked.

`TENSOR_CUDA_HOME` names the CUDA folder.

### 1.1 The Falcon reference library

The key holders generate validators' Falcon-512 root keys with `falcon-reference.so`, and the service uses it to
check Falcon signatures in genesis grants (see [runtime.md](runtime.md), section 3.4). It is not part of the
bundle; it is supplied beside it.

| Item | Value |
|---|---|
| Source | Algorand Falcon, commit `19f185792c39326bebc173b2a100c2c247423be3` |
| Source archive SHA-256 | `69c20fe01baa66f0bd160508735aa709a75a3b7f570a07376f4357c5292c3847` |
| Build command | `cc -shared -fPIC -O2 codec.c common.c deterministic512.c falcon.c fft.c fpr.c keygen.c rng.c shake.c sign.c vrfy.c` |
| Compiler | GCC 13.3.0 (Ubuntu 24.04, `13.3.0-6ubuntu2~24.04.1`) |
| Output SHA-256 | `4728a89b110a8ea3a37d347e33c56c2d322514bccdafb14f4712ca7bdbee96c6` |

That build reproduces the production library byte for byte. `scripts/build-falcon-reference.sh` fetches the
pinned archive, checks its hash, builds it in an `ubuntu:24.04` container and checks the output hash. Keep the
upstream integer-emulation configuration unchanged.

## 2. The build chain

Three scripts, each calling the next:

```
build-production.sh OUT [SOURCE_LABEL] [PROFILE]
  -> build-sparse-arrival.sh OUT
       -> pinned/build.sh OUT all
            -> cb_term_fixture_build.sh live-stream   (the ordering module)
```

### 2.1 `build-production.sh`

1. Reads `profiles/PROFILE.json` (default `production`; the production profiles are listed in section 2.4).
2. **Drops every switch from the caller's environment** that a later script would read: every variable named
   `TC_*`, `PINNED_*`, `EXTRA_ORDERING_DEFINES`, `EXTRA_SINK_FLAGS`, `SINK_EXTRA_*` or `EXPECT`. Nothing from the
   caller picks code.
3. Exports the profile's `build` map.
4. Keeps two caller settings, which change build time and target cards but not the code:
   `PINNED_SPLIT_COMPILE` (nvcc `--split-compile N`) and `TC_CUDA_ARCH` (the SASS target, section 2.5).
5. Runs `build-sparse-arrival.sh OUT`.
6. Writes the marker `OUT/PROFILE.json` (section 3.2).

### 2.2 `build-sparse-arrival.sh`

This script turns the profile's switches into compiler defines for the two large modules and into the bundle's
runtime environment.

- Sets `EXPECT=none`: the result is not compared with `expected.sha256` (section 5).
- Sets the account and session table sizes (`TC_TRAFFIC_ROOTS`, `TC_TRAFFIC_SESSIONS`). Above 1,024 roots it
  rounds the account table up to a power of two (`TC_MARKET_ACCOUNTS`; 131,072 for 100,000 roots) and turns on the
  large-scale switches `TC_CB_100K_SCALE`, `TC_CB_LAZY_KEY_TABLES`, `TC_AUTH_MERKLE_AUTHORITY`,
  `TC_CB_INDEX_RECEIPT_QUERIES`, `TC_CB_INDEX_QUERY_KEYS` and `TC_CB_SPARSE_NORMALIZATION`.
- Adds a fixed list of ordering defines (the `TC_CB_TERM_ARRIVAL*` and `TC_CB_TERM_MIXED_*` family) and sink
  defines (the `TC_PACKED_*`, `TC_CB_SPARSE_*` and related family). These are not profile choices; they are the
  code paths the production modules are built with.
- With `TC_CB_EDGE_SIGNATURE=1` (production), adds the leader's ingress signature checking (`TC_CB_INGRESS_AUTH`)
  and the switches it needs on both modules, and has the sink settle admission before matching
  (`TC_CB_CHECK_BEFORE_MATCH`).
- Adds the worm switches (`TC_WORM_VIEW`, `TC_WORM_GUARD`, `TC_WORM_PROPOSED`) and the no-disk switches
  (`TC_TERM_NODISK`, `TC_TERM_NODISK_ISSUED_KEY`) when set. `TC_WORM_VM=1` builds the Worm VM v2 into both modules
  and adds its sink entries (`tc_live_sink_worm_vm_open`, `_read`, `_export`, `_layout`, `_timing`;
  [worm.md](worm.md)).
- Writes a profile overlay: the environment the bundle's `profile.json` will carry (for example
  `TC_TERM_NODISK=1`, `TC_NATIVE_WAL_MASK=0`, `TC_TERM_NODISK_ARCHIVE_BYTES` of 4 GiB, `TC_TERM_CHECKPOINT_S=10`).
- Runs `pinned/build.sh OUT all`, then `rolling_release.py --check` in the new bundle, which checks every file
  against `SHA256SUMS`.

### 2.3 `pinned/build.sh`

1. Checks the `nvcc` version. Refuses an existing output directory.
2. **Host pieces** (section 3.1). Each source is compiled under the file name it was first built with, because
   object files record the source name.
3. **Clock module**: `nvcc -cubin -arch=sm_80 core_b_live_clock.cu`. For any `sm_8x` target it stays `sm_80`;
   another major version gets the target architecture.
4. **Execution (sink) module**: one `nvcc` call whose argument list is `sink-original-nvcc-arguments.json`
   (about 150 `-D` flags, `-cubin -std=c++17 -O2 -Xptxas=-O1`), with the source path pointed at
   `core_b_live_sink.cu`, the two recorded DOCA include paths replaced by `-DTC_GPUNETIO=0`, the `--entries`
   list extended, `-arch` set to the target, and `SINK_EXTRA_FLAGS` inserted.
5. **Ordering module**: `cb_term_fixture_build.sh live-stream` with fixed `TC_TERM_BUILD_*` settings
   (`TC_TERM_BUILD_GPUNETIO=0` among them: `-DTC_GPUNETIO=0` in place of the DOCA include paths), through a
   wrapper that makes `nvcc` emit PTX for the target instead of a cubin and adds
   `-DTC_CB_TERM_INLINE_WAL_PREPARE=1` and the ordering defines. The base flags are `c4k.flags`. The PTX then goes
   through `ptxas -arch TARGET -O1`.
6. **Key holder module**: `nvcc -cubin -std=c++17 -O3 -arch=TARGET protocol/key_holder.cu`.
7. Copies the bundle's text files (the driver, `profile.json`, `rolling_release.py`, `README.md`, `evidence/`),
   merges the overlay into `profile.json`, and records the build's runtime halves there (`TC_TERM_OPEN_CLIENTS`,
   `TC_TERM_ROW_PROOFS`, `TC_TERM_CREDIT`, `TC_TERM_ORACLE_CASH`, `TC_MARKET_ORDERS`, `TC_TERM_MARKET_TRANSFER`
   with the registry's capacity, `spot` with the spot sink's own stack and ring sizes, and `cuda_arch` when not
   `sm_86`).
8. Writes `SHA256SUMS` over every file in the bundle, in sorted path order.
9. Moves the ordering PTX beside the bundle, to `OUT.build/`. It is not in `SHA256SUMS`.

Three switches also change these steps. With `TC_MARKET_TRANSFER=1` both modules get
`-DTC_MARKET_TRANSFER=1 -DMAX_TRANSFER_MARKETS=N` and the shared-USDC entries. With `-DTC_WORM_VM=1` among the
ordering defines, the ordering module exports the leader's tick entries (`tc_term_worm_vm_ticks`,
`tc_term_worm_vm_arm`). With `-DTC_SPOT=1` in `SINK_EXTRA_FLAGS`, the sink is the spot market's: the futures
engine's switches (`TC_ENGINE`, `TC_INDEX_PAR`, the `TC_CO_*` family and the switches that need them) are dropped
from the recorded argument list, and the engine's kernels from its entries.

### 2.4 Build switches in the production profiles

The `build` map of `production.json`:

| Switch | Value | Effect |
|---|---|---|
| `TC_TEST_FAUCET` | `0` | The test faucet is compiled out. Every deposit request is `UNKNOWN_OP`, and the sink refuses an opening with the faucet flag |
| `TC_OPEN_CLIENTS` | `1` | The leader takes API requests from any source address |
| `TC_TRAFFIC_ROOTS` | `100000` | Account roots in both modules |
| `TC_TRAFFIC_SESSIONS` | `131072` | Session table size in both modules |
| `TC_CB_EDGE_SIGNATURE` | `1` | Ingress signature checks on the leader before ordering, and admission settled before matching |
| `EXTRA_SINK_FLAGS` | `-DTC_SERVICE_OPENING=1 -DTC_CB_TERM_RANGE_RING=1` | The sink opens from a carried opening and uses the range ring |
| `EXTRA_ORDERING_DEFINES` | `-DTC_CB_TERM_RANGE_RING=1 -DTC_CB_TERM_RANGE_CAP=129` | The ordering module uses the range ring, with 129 physical range slots |
| `TC_ROW_PROOFS` | `1` | Each reply row is sent with its receipt leaf and audit path (`TC/api-proof/v1`) |
| `TC_CB_REFUSED_CONTROLS` | `1` | A refused control request (a replayed grant, a bad root signature) is not a barrier in execution |
| `TC_WIDE_BOOK` | `0` | 4,096 resting-order slots per book |
| `TC_WORM_VIEW` | `1` | The worm's read-only view of the committed book (see [worm.md](worm.md)) |
| `TC_WORM_GUARD` | `1` | The `WORM` and `WORM_PLACE` events and the on-chain guard |
| `TC_TERM_NODISK` | `1` | No disk on the voting path; the fast key issued by the key holders (`TC_TERM_NODISK_ISSUED_KEY`) |

The other production profiles change that map as follows:

| Profile | Changes to `production.json`'s map | What it builds |
|---|---|---|
| `production-credit` | `TC_CREDIT=1`, `TC_ORACLE_CASH=1` | The AMBA credit line for the house maker, and account collateral into the oracle and back (`TC_ORACLE_CASH` requires `TC_CREDIT`) |
| `production-credit-transfer` | `production-credit`'s, plus `TC_MARKET_TRANSFER=1`, `MAX_TRANSFER_MARKETS=64`; `EXTRA_ORDERING_DEFINES` without the range cap | Shared USDC between the futures markets ([markets.md](markets.md#usdc-between-markets)) |
| `production-credit-vm` | `production-credit`'s, plus `TC_WORM_VM=1` | The Worm VM v2 beside the house worm ([worm.md](worm.md)) |
| `production-credit-vm-transfer` | `production-credit-transfer`'s, plus `TC_WORM_VM=1` | Both |
| `production-credit-vm-spot` | `TC_SPOT=1` and `-DTC_SPOT=1` in `EXTRA_SINK_FLAGS`, `-DTC_WORM_VM=1` in `EXTRA_ORDERING_DEFINES`; without `TC_WORM_VIEW` and `TC_WORM_GUARD` | The AMBA/USDC spot market's bundle ([markets.md](markets.md#the-ambausdc-spot-market)). Its sink has no worm, credit line or oracle cash; its ordering module is the VM-on one, which signs the AMBA observations |

`-DTC_SPOT=1` in `EXTRA_SINK_FLAGS` is what selects the spot sink (`pinned/build.sh`); `TC_SPOT=1` in the map is what
the service checks. The spot bundle runs beside the futures bundles in the same service. A
`production-credit-vm-spot-transfer.json` profile also exists, but it does not build: the spot sink refuses
`TC_MARKET_TRANSFER` at compile time (`tc/switches_core_b.cuh`).

Each profile also has a `compiled` table (switches fixed in the build's argument lists, with the reason each is
kept), an `environment` map that the service applies, a `switches` table that marks run-time switches as kept or
removed, and `ranges` for the values the driver range-checks.

### 2.5 Target GPU architecture

`TC_CUDA_ARCH` sets the SASS target of the ordering, execution, key holder and ingress modules. It must match
`sm_NN` or `sm_NNN`. The default is `sm_86` (NVIDIA Ampere), the target the pinned reference hashes were made
for. Any other value requires `EXPECT=none` and is recorded in the bundle's `profile.json` as `cuda_arch`, and in
the marker.

The production validators run NVIDIA Ada Lovelace GPUs, and their bundle is built with `TC_CUDA_ARCH=sm_89`. The
Worm VM v2 reference kernels also target `sm_89`.

## 3. The bundle

### 3.1 Contents

| Path | Contents | Loaded in production |
|---|---|---|
| `bin/source-core-b-adjacent-3060.cubin` | Ordering module | Yes |
| `bin/sink-private-fast-commit-3060.cubin` | Execution module | Yes (`TC_TERM_LIVE_SINK`) |
| `bin/key-holder-3060.cubin` | Key holder module (`key_holder.cu`) | Yes, by the key holders |
| `bin/receipt-clock.cubin` | `%globaltimer` sampler | Yes (`TC_TERM_LIVE_CLOCK_CUBIN`) |
| `bin/libudp-wire-clock-3060.so` | UDP bridge (`udp_bridge.cc`) | Yes |
| `bin/libnodisk-vote.so` | Background vote file writer (`nodisk_vote.c`) | Yes (`TC_TERM_NODISK_LIBRARY`) |
| `bin/libastra-tap1-ready-wal-64accbef.so` | Synchronous vote journal (`native_vote.c`) | No (`TC_NATIVE_WAL_MASK=0`) |
| `bin/libastra-tap1-archive-ready.so` | Release/acquire atomics (`atomics.c`) | Named by `TC_TERM_WAIT_ECHO_LIBRARY`; its use is off (`TC_TERM_WAIT_ECHO_ROLES=0`) |
| `bin/libterm-mapped-echo-integration.so` | Mapped echo atomics (`mapped_echo_atomic.c`) | No (`TC_TERM_FUNDED_MAPPED_BODY_ECHO=0`) |
| `bin/rx-ingest.cubin` | Mapped receive ring ingest (`rx_ingest.cu`) | No (`TC_TERM_RX_MAPPED` unset) |
| `bin/cb-term-api-body-bound-gap-3060` | C++ UDP load client (`cb_term_api_body_bound.cc`) | No; a benchmark client |
| `driver/` | The Python driver, `bridge/udp_bridge_lib.py`, `libnotice-graph.so` (`notice-graph.cc`), `ingress-probe-sm86.cubin` (`ingress-probe.cu`) | The Python driver yes; the last two no |
| `profile.json` | The runtime environment of every endpoint | Yes |
| `rolling_release.py`, `README.md`, `evidence/` | The reference image's runner, notes and records | No |
| `SHA256SUMS` | SHA-256 of every file above | Checked by the service |
| `PROFILE.json` (for example `production.json`) | The marker | Checked by the service |

The house worm's runtime `libworm.so` and model `house0.model` are built separately from `worm.cu` and
`worm.py` and are not in the bundle (see [worm.md](worm.md)).

### 3.2 The marker

`build-production.sh` writes `OUT/PROFILE.json` after the bundle is complete:

```json
{
 "profile": "production",
 "build": { "...": "the profile's build map, exactly" },
 "source": "SOURCE_LABEL (free text; 'unknown' if not given)",
 "cuda_arch": "sm_89",
 "built": "UTC build time, %Y-%m-%dT%H:%M:%SZ",
 "sha256sums": "SHA-256 of SHA256SUMS"
}
```

The marker is not listed in `SHA256SUMS`.

### 3.3 What the service checks

`service.py --profile NAME` (and `--check-profile`, which the start script runs first) refuses to start unless:

- the bundle has the marker `NAME.json` and every `build` switch in it equals the profile's;
- every file listed in `SHA256SUMS` exists and has that hash;
- the bundle's `profile.json` has the profile's `bundle_environment` values (`TC_TERM_OPEN_CLIENTS=1`,
  `TC_TERM_ROW_PROOFS=1`, `TC_TERM_NODISK=1`), which only a build with the matching switches writes;
- the run-time environment and the service flags are the ones the profile allows.

These checks tie a running service to a bundle built from the profile. They do not tie the bundle to a source
commit (section 5).

## 4. The reference image and `expected.sha256`

`pinned/build.sh` was first written to rebuild one earlier measured image byte for byte, and
`expected.sha256` holds that image's hashes. With `EXPECT` unset, `build.sh` compares its output with that file.
That comparison applies only to the reference configuration (`sm_86`, no production switches). Production builds
always run with `EXPECT=none`. **There are no published expected hashes for the production configuration yet.**

## 5. Known reproducibility gaps

The goal is that anyone can rebuild the production bundle from a public commit and get the hashes the
validators run. These gaps stand in the way today:

1. **Symbol names depend on an absolute source path.** nvcc seeds the names of internal-linkage device symbols
   (`_INTERNAL_xxxxxxxx_`, `_GLOBAL__N__xxxxxxxx_`) from the absolute path of the main source file. To match the
   reference image, `build.sh` runs `nvcc -dryrun`, replaces the `--orig_src_file_name` and
   `--orig_src_path_name` values given to `cicc` with two fixed original paths (`ordering_orig`, `sink_orig`),
   and runs the resulting commands. Those paths are machine paths from the original build. A public build must
   either compile at one fixed path (for example inside a container) or change this scheme. `PINNED_PLAIN_NVCC=1`
   skips the substitution; then only that 8-hex seed differs.
2. **The marker names its source as free text and stamps a build time.** `source` is whatever label the builder
   passes, not a commit. `built` changes on every build. The marker should name an exact commit, and the build
   time should stay out of anything that is hashed.
3. **Host compilers are not pinned.** The host libraries are compiled with whatever `gcc` and `g++` are on
   `PATH`, against the system's OpenSSL and C library headers. The cubins also depend on the host system headers
   through preprocessing. The reference image used GCC 11.4.0 on Ubuntu 22.04; nothing enforces it.
4. **No published hashes for production** (section 4).
5. **The recorded sink argument list holds the original absolute paths.** `build.sh` rewrites them at build
   time. The public build should carry a list without them.
6. **The house worm's library and model are outside the bundle and its `SHA256SUMS`.** The model is
   deterministic (`worm.py house0` writes its weights exactly) and its SHA-256 identifies it on chain, but the
   service does not check `libworm.so` against a pinned hash.
7. **Two kernel source trees.** The ordering and sink modules are built from two snapshots that differ in five
   shared files. This does not stop reproduction, but a reviewer must read both.

The Falcon reference library is reproducible (section 1.1).

## 6. Testing

### 6.1 Checks inside every production run

| Check | Where | Effect of failure |
|---|---|---|
| `tc_live_sink_private_gate_kat` | Run by the leader's driver at start (`TC_TERM_TEST_PRIVATE_PREFIX` is set to `0` in production) | The run aborts |
| `tc_live_ingress_auth_owned_kat` | Run by each driver at start when ingress authentication is on | The run aborts |
| Opening check | Each sink checks its loaded opening against the previous term's term-end statement before executing | The sink refuses to open |
| Certificate and row-proof checks | The service checks every reply's result certificate and row proof | The reply is not reported as committed |
| Independent replay | The service replays every applied request with its own book (`oracle.py`, class `Book`) and compares the outcome | A difference is reported |
| Export comparison | At each term end, validators' exports are compared (`recovery_verdict`) | The market halts on a mismatch |

### 6.2 Known-answer tests, vectors and reference models

These need no GPU. Most are plain Python 3 with the standard library; a few use the `cryptography` package for
Ed25519. Some take the Falcon reference library (section 1.1), the RFC 8032 text and the Wycheproof Ed25519 data
as inputs. The RFC 8032 text has SHA-256
`ed63657ff389301282b169b0abde9b5dd2c7e4d524fdfa5da6ff3094fc93c4c3`; `ed25519_vectors.py` pins the Wycheproof data.

| Kind | Files | What they establish |
|---|---|---|
| Wire and crypto vectors | `auth_vectors.py`, `consensus_vectors.py`, `falcon_vectors.py`, `ed25519_vectors.py`, `slh_dsa_vectors.py`, `state_vectors.py`, `settlement_vectors.py`, `collateral_vectors.py`, `*_vectors.json` | Expected bytes computed independently with Python `struct` and `hashlib`, not taken from the CUDA code |
| Crypto import provenance | `import-falcon-verify.py`, `import-falcon-sign.py`, `import-ed25519.py`, `import-ed25519-ref10.py` (each with `--check`) | The imported third-party arithmetic matches its pinned upstream files |
| Commitment models | `commitment_v2_model.py`, `format_b_model.py`, `checkpoint_export.py` with `checkpoint_root_vectors.json` and `checkpoint_host_check.py` | State roots, receipt formats and checkpoint layouts, recomputed on the host |
| Row proofs | `row_proofs.py` with `row_proof_vectors.json` | A reply row checks against its certified receipt root |
| Matching and collateral models | `cancel_scan_model.py`, `chunked_levels_model.py`, `oracle.py` (`Book`) | Independent statements of the book and collateral rules |
| Protocol models | `chain_model/`, `handoff_model/`, `through_model/`, `slots_model/` | Executable models of voting, hand-off, and maker-slot rules. Some model earlier designs; each says which document it models |
| Lean proofs | `CoreB*.lean` (Lean 4.19.0: `lean tests/FILE.lean`) | Properties of the matching, capacity and repair arithmetic that the CUDA routines named in each file implement |
| Worm reference | `worm.py` (`cases`, `check`, `reoffer-cases`, `reoffer-check`) | The house worm's quotes against a pure-Python statement of its policy |
| Worm VM v2 | `cargo test -p tensor-worm-vm`; `worm_vm_selftest.cu` built as host C++17 with `TC_WORM_VM_HOST_ONLY`; `test_worm_sdk.py` | The specification's conformance vectors (Appendix B of the spec) |

### 6.3 Mutation tests

A mutation test builds an isolated copy of a kernel with one deliberate defect and requires the test to fail
with a **specified assertion mask**. A build error or an unrelated failure is not a pass. A builder stops if the
text it edits is no longer present exactly as often as it expects; that is a finding about the builder.

Mutation builders exist for the protocol suites (`crypto_mutations.py`, `auth_mutations.py`,
`consensus_mutations.py`, `io_mutations.py`, `stream_mutations.py`, `arrival_mutations.py`,
`commitment_v2_mutations.py`, `root_kept_mutations.py` and others) and for the execution suites
(`format_b_mutations.py`, `collateral_chain_mutations.py`, `chunked_levels_mutations.py`,
`cancel_scan_mutations.py` and others). The production build has its own deliberately broken variants selected by
defines, for example `-DTC_RECOVERY_MUTANT_POSITION_ONLY=1`, `-DTC_RECOVERY_MUTANT_TRUST_PEER=1` and
`-DTC_LIVE_SINK_MUTANT=1`.

**Status for the public release.** Many GPU suites and mutation runners were written against the earlier
prototype kernels, not the production modules, and many still assume particular hosts and paths. They will be
published once they run on a stranger's machine against the production modules. The vectors and models in 6.2
come first.

### 6.4 What needs a GPU

| Needs no GPU | Needs a GPU |
|---|---|
| Compiling every module (`nvcc` and `ptxas` need no GPU or driver) | Running either production module |
| Vectors, reference models, Lean proofs | GPU suites and mutation tests |
| Worm VM v2 Rust reference, host build of the CUDA reference, SDK tests | Worm VM v2 GPU replay (`worm_vm_selftest --gpu`) |
| `worm.py` reference | `worm kat` (the house worm runtime on a card) |
| `rolling_release.py --check` (hash checks) | Key holders in production mode (`--card N`) |

A missing GPU is always an error in the GPU suites, never a silent fallback to a CPU path.

### 6.5 A compiler hazard to know about

nvcc 12.9 copies large structures with 16-byte vector moves when the destination is 16-byte aligned, without
requiring the same of the source. A change that makes a member 8 bytes longer can move a later structure onto an
8-byte boundary; a copy from it then stops the kernel with CUDA error 716 (misaligned address). Nothing fails at
build time. Keep structure sizes a multiple of 16, and after a layout change inspect the PTX
(`ptx_vector_alignment.py`) and run every suite that includes the structure.
