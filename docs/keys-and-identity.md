# Keys and identity

This document describes every key the Amoeba L1 uses: who holds it, what it signs, what verifies the signature, and
where that verification runs. It covers validators (Falcon roots, hot keys, bridge keys, SLH-DSA identity keys, key
holders), user accounts (roots, sessions, post-quantum pairs), replay protection (nonces) and rotation.

Production code is the reference. Symbols are cited as `file: symbol`. Status markers:

- **Production**: compiled into the production bundle and used by the production profile.
- **Implemented, off**: in the production code, but not enabled by the production profile in this tree.
- **Designed**: specified, not built.

All multi-byte integers are little-endian. `pad32("text")` means the ASCII text followed by zero bytes up to 32
bytes. `H` is SHA-256.

## 1. Signature schemes

| Id | Scheme | Public key | Signature | Where it is verified |
|---|---|---|---|---|
| `0x01` | Ed25519 | 32 B | 64 B | On the card (`crypto/ed25519*.cuh`); on Solana (the native Ed25519 program) for bridge releases |
| `0x02` | Falcon-512, deterministic "det512" variant | 897 B | 2 to 713 B (compressed) | On the card (`crypto/falcon_verify.cuh`) |
| `0x03` | SLH-DSA-SHA2-128s (FIPS 205, pure form with a context string) | 32 B | 7,856 B | On the card (`crypto/slh_dsa.cuh`); on the host with `tensor-slh` for some service checks |
| `0x04` | ML-DSA-44 | | | Reserved id. Not built |

The scheme ids are defined in `auth_wire.cuh` (`SCHEME_ED25519`, `SCHEME_FALCON`). `0x00` is never a scheme. A
Falcon public key starts with the header byte `0x09` and its coefficients must decode below q (`modq_decode`); a
key that fails this is refused wherever a key is accepted (`committee.cuh: configure`, `auth.cuh: apply_with`).

The Falcon code on the card is the Algorand Falcon reference arithmetic (MIT), imported by the scripts in
`scripts/import-falcon-*.py`. The host side uses the same reference built as a shared library
(`falcon-reference.so`, rebuilt by `scripts/build-falcon-reference.sh`).

## 2. Overview

| Key | Scheme | Lifetime | Held by | Signs | Verified by |
|---|---|---|---|---|---|
| Validator root | Falcon-512 | Life of its key holder process | Key holder, on the card | Hot-key grants | Every card, when it loads a committee description |
| Validator hot key | Ed25519 | One term | The term's ordering module, on the card | Votes, receipts, result certificates, term-end statements, bridge deposit observations (USDC and AMBA), shared-USDC transfer observations | Every card |
| Validator bridge key | Ed25519 | Life of its key holder process | The term's ordering module, derived on the card | Bridge release messages (USDC and AMBA), withdraw facts, shared-USDC transfer facts | Solana (`amoeba_bridge` / `amoeba_carryover`), and the validator's own card for facts |
| Validator identity key | SLH-DSA-SHA2-128s | Life of its key holder process | Key holder, on the card | Term-end statements only | Every card, at the next term's opening check |
| Account root | Falcon-512, optionally paired with SLH-DSA | Until a `ROOT_CHANGE` | The user | Grants, revocations, cash (deposit, withdraw, oracle in, transfer out), root changes, Worm VM v2 registrations and controls | Every card, at execution |
| Account session | Ed25519 or Falcon-512 | Until revoked | The user | Trades and cancels, and a worm's `PAUSE` | Every card, at execution |

## 3. Validator keys

### 3.1 The key holder

`validator_keys.py` (class `KeyHolder`, `serve`) is one long-lived process per validator. It outlives every term;
each term's endpoints are new driver processes that obtain the keys from it.

At start the holder makes three secrets on the host CPU, from `getrandom()`:

| Secret | Size | How it is made |
|---|---|---|
| Falcon-512 private key | 1,281 B (public 897 B) | `falcon_det512_keygen` of the Falcon reference library, its PRNG seeded with 48 bytes from `getrandom()` (`shake256_init_prng_from_seed`) |
| Bridge secret | 32 B | `getrandom()` |
| SLH-DSA identity seed | 48 B | `getrandom()` |

The host pages that hold them are anonymous, locked (`mlock`; the holder refuses to start if it cannot lock),
marked `MADV_DONTDUMP` and `MADV_WIPEONFORK` (class `Secret`). The process is made non-dumpable
(`PR_SET_DUMPABLE` 0) and writes no core file (`harden`).

**Production (`--card N`).** The holder opens a CUDA context on card N that it keeps for its whole life
(class `CardKeys`), copies the Falcon private key and the bridge secret into card memory, and erases the host
pages. The SLH-DSA identity key is generated on the card from the seed (`key_holder.cu:
tc_key_holder_slh_keygen`), the seed is erased, and only the 32-byte public key leaves the card. From then on the
holder keeps them in that card's memory. They are lost with the process: a restarted holder is a new identity.
No key is ever written to a file.

Two limits apply. First, at each term start the term's driver asks the holder to `issue` the Falcon private key
and the bridge secret. The holder copies them from the card into host memory and sends them over its socket, and
the driver copies them into its own card. For that interval they are in host memory. Second, the holder serves
any process that runs under its own uid (`SO_PEERCRED`). Such a process can ask for a grant on a configuration of
its choosing, then `issue` the secrets for it. So the keys are protected from other users on the host, not from
the holder's own user or root.

**Test (`--test-host`).** The secrets stay in the locked host pages, and the hot public key and identity key are
derived on the host. TEST genesis tools can also use public "recipe" keys that anyone can recompute; the production
profile refuses them (section 3.7).

The holder answers one JSON request per connection on a Unix socket in a directory of mode 0700, and only to peers
with its own uid (`SO_PEERCRED`, `peer`):

| op | Answer | Who asks |
|---|---|---|
| `public` | Falcon public key, holder instance id, identity public key | Genesis tool, service |
| `grant {configuration, purposes}` | The hot public key and the Falcon signature of the grant statement for that configuration (section 3.2), made on the card | Genesis tool |
| `bridge_public` | The bridge public key | Service (to plan the Solana attester set) |
| `slh_sign {message}` | An identity signature, only for a term-end statement (232 bytes, domain checked) | Term driver |
| `issue {configuration, purpose}` | The Falcon private key or the bridge secret itself | Term driver |

An `issue` is refused unless this holder made a grant for that configuration, and is answered at most once per
(configuration, purpose). With `--card` the secret is copied from the card into fresh locked host pages, sent and
erased; the driver receives it into locked pages (`load_secret`), copies it to its own card and erases its copy.
The once-per-configuration rule means that two processes never hold one validator's key for one term, so a driver
that lost its memory of a term's votes cannot vote in that term again.

### 3.2 Hot keys and their grants

A hot key is the Ed25519 key a validator signs with during one term. It is derived on the card from the Falcon
private key and the term's configuration identity (`hot_key.cuh: hot_derive`):

```
seed = H(pad32("amoeba/tensor/hot-key/v1") || configuration (32) || validator index (u32) || Falcon private key (1,281))
hot key = Ed25519 key pair from seed
```

The Falcon root grants it by signing a 108-byte statement (`hot_key.cuh: hot_statement`, `HOT_STATEMENT_BYTES`):

```
pad32("amoeba/tensor/hot-grant/v1") || configuration (32) || validator index (u32) || hot public key (32) || purposes (u64)
```

The key holder makes the grant on its card (`key_holder.cu: tc_key_holder_grant`): the card derives the hot key,
signs the statement with Falcon, verifies the signature against the validator's public key, and returns only the
hot public key and the signature. The holder verifies the signature again on the host. The host never computes a
production hot key. In each term the driver obtains the Falcon key with `issue`, and the card derives the hot key
again and refuses to start unless it equals the granted one
(`core_b_term_funded_stream_fixture.cuh: tc_term_funded_identity`, built with `TC_TERM_NODISK_ISSUED_KEY`).

**Purposes** are bits (`HotPurpose`): `HOT_RECEIPTS` = 1, `HOT_VOTES` = 2. A grant naming any other bit is refused.
`hot_permits` decides which messages a purpose may sign, by their 32-byte domain and, for some, their exact length:

| Domain | Length | Purpose | What it is |
|---|---|---|---|
| `amoeba/tensor/vote/v2` | | votes | Proposals, phase votes, timeouts, new-view reports |
| `amoeba/tensor/early-receipt/b1` (format B) | | receipts | Receipts |
| `amoeba/tensor/rolling-receipt/v1` | 160 | receipts | Rolling receipts |
| `amoeba/tensor/batch-root/v1`, `node-receipts/v1`, `batch-avail/v1` | | receipts | Batch path promises |
| `amoeba/tensor/core-b/result/v1` | | receipts | Result votes |
| `amoeba/tensor/result-cert/v1` | 204 | receipts | Result certificates |
| `amoeba/tensor/term-end/v1` | 232 | receipts | Term-end statements (section 3.5) |
| `amoeba/bridge/deposit/v1` | 80 | receipts | Bridge deposit observations (see `bridge.md`) |
| `amoeba/bridge/deposit-key/v1` | 112 | receipts | Opening deposit observations (see `bridge.md`) |
| `amoeba/xfer/in/v1` | 200 | receipts | Shared-USDC transfer observations (transfer builds; see `markets.md`) |
| `amoeba/bridge/deposit-amba/v1` | 80 | receipts | AMBA deposit observations, the figures kind 23 carries (VM-on ordering modules; see `bridge.md`) |
| `amoeba/bridge/open-amba/v1` | 112 | receipts | The spot market's AMBA opening deposit observations (VM-on ordering modules; see `bridge.md`) |

Some rows depend on build switches; the production bundle builds the Core B (`core_b_*` files; see [code-map.md](code-map.md)), batch and term-receipt paths.

**Committee description and genesis id.** Each validator's grant travels in the committee description as 757 bytes
(`HOT_GRANT_BYTES`: key 32, purposes u64, signature length u32, signature zero-padded to 713). When a card loads the
description it checks every grant once (`accept_hot_grant`): known purposes, a valid Falcon signature by that
validator's root over this configuration, a canonical Ed25519 point of prime order, and no hot key shared with
another validator. An all-zero grant means the validator sits the term out; the granted weight must still reach the
quorum (`accept_hot_grants`). The genesis id then commits to the grants (`bind_grants`):

```
grant_id[i] = H(pad32("amoeba/tensor/vote-grant-id/v1") || statement i)
genesis id  = H(pad32("amoeba/tensor/genesis/v2") || configuration || N (u32) || grant_id[0] || ... || grant_id[N-1])
```

The configuration identity itself (`committee.cuh: configure`) is

```
H(pad32("amoeba/tensor/genesis/v1") || network (32) || R (u32) || R account root keys (897 each)
  || N (u32) || N x (validator Falcon key (897) || weight (u64))
  [|| R x 32 SLH halves, only if any is non-zero]
  [|| deprecation section length (u32) || the section, only if present]
  [|| pad32("amoeba/tensor/validator-slh/v1") || N x 32 identity keys, only if present])
```

The optional parts are hashed only when present, so a configuration without them keeps its earlier identity. The
quorum is `total - (total - 1) / 3` of the weights (more than two thirds).

Hot keys have no expiry, revocation or limit inside a term. They change at every term, because every term has a
new configuration.

### 3.3 The bridge key

The bridge key is the Ed25519 key that Solana's attester set names. It is derived on the card when the term's
driver attaches the bridge board (`core_b_bridge_sign.cuh: tc_term_bridge_attach`):

```
seed = H(pad32("amoeba/bridge/attester-key/v2") || bridge secret (32))        production (key holder)
seed = H(pad32("amoeba/bridge/attester-key/v1") || Falcon private key (1,281)) TEST recipe validators only
```

The card tells v1 from v2 by the secret's length. The key is the same in every term and every market chain, so
Solana's set does not change at each term. It changes only when the key holder restarts. The ordering module signs
with it only two message kinds that the execution sink produced in device memory: a 176-byte release message and a
128-byte withdraw fact (see `bridge.md`). The `bridge_public` op derives the same public key on the host from a
copy of the secret in locked pages.

### 3.4 The validator identity key (SLH-DSA)

**Status: implemented, off.** The code is in production; the production profile in this tree does not pass
`--validator-identity`, so production genesis descriptions carry no identity section.

Each validator's identity key is an SLH-DSA-SHA2-128s key made on its card (`tc_key_holder_slh_keygen`, one block
of 256 threads). Its 64-byte secret never leaves the card. It signs only term-end statements: the kernel
`tc_key_holder_slh_sign` refuses any message that is not 232 bytes starting with `pad32("amoeba/tensor/term-end/v1")`,
signs with the context string `amoeba-l1 validator`, and checks its own signature before returning it.

The identity keys enter a committee description as an optional last section: N x 32 bytes, then the 8 bytes
`VSLHID01` (`runtime/genesis.cuh: description_sections`). Each must be non-zero and no two equal (`configure`).
They are hashed into the configuration identity (section 3.2) and into the next-validator-set digest (section 3.5).

### 3.5 Term transitions

At the end of a term each validator signs a 232-byte term-end statement (`core_b_live_sink.cu: term_end::message`):

```
pad32("amoeba/tensor/term-end/v1") || chain id (32) || ending term's genesis id (32) || end position (u64)
|| end node (32) || opening hash of the next term (32) || root-keys digest (32) || next-validator-set digest (32)
```

The next-validator-set digest (`term_end::validator_set`, `validator_keys.py: set_digest`) is

```
H(pad32("amoeba/tensor/next-validators/v1") || N (u32) || N x (Falcon public key (897) || weight (u64))
  [|| pad32("amoeba/tensor/validator-slh/v1") || N x identity key (32)])
```

So the ending committee hands over the next committee's Falcon keys, weights and (if present) identity keys. A key
holder that restarted during a term brings its new key in at this handover.

The opening hash includes the market's deprecated-scheme set (`pad32("amoeba/tensor/deprecated/v1") || set (u32)`,
only when non-zero), so the set the next term opens with is signed by the ending committee. A set can only grow.

**The opening check** (`core_b_live_sink.cu: tc_live_sink_check_opening`) runs on every card before anything
executes. For a term that carries a chain, the proof holds the previous genesis id and configuration, the previous
committee rows, the end anchor, the three signed hashes, the previous term's grants, and the hot-key signatures.
The card checks, with these refusal reasons:

| Reason | Refused when |
|---|---|
| 2 | The loaded state cannot be hashed as an opening |
| 3 | The proof's form or length is wrong |
| 4 | This genesis's network field does not commit to the previous genesis, the anchor and this opening |
| 5, 6 | The signed opening hash or root-keys digest differ from what this card loaded |
| 7 | The previous term's grants do not check or do not give the previous genesis id |
| 8 | A hot-key signature is invalid, out of order, or by a validator without the receipts purpose |
| 9 | The hot-key signers' weight is below the previous committee's quorum |
| 10 | This genesis's committee is not the signed next-validator set |
| 11 | An SLH-DSA identity signature (in the optional `SLHSIGS1` trailer) does not verify |
| 12 | The identity signers' weight is below the quorum |
| 13 | The opening has a deprecated scheme but no identity signatures |

Reason 13 is the scheme-switch rule: after a chain's first term, a deprecation takes effect only if more than two
thirds of the ending committee's weight signed the term end with their identity keys as well as their hot keys. A
chain's first term may carry a deprecation in its genesis; that genesis is its root of trust.

**Limit.** The card takes the previous committee's rows, its configuration identity and the trailer's identity
keys as the proof gives them. It recomputes the previous genesis id from the configuration identity and the grants,
not the configuration identity from the rows. A verifier anchors a term by walking the links back to the chain's
first genesis.

### 3.6 Validator rotation

| Event | What changes | How it propagates |
|---|---|---|
| New term | Hot keys | New configuration, new grants, new genesis id |
| Key holder restart | Falcon root, bridge key, identity key | The next validator set names the new Falcon (and identity) key; terms that began before the restart keep running on the key their card holds; Solana's attester set needs a `SetAttesters` by the bridge authority |
| Holder crash mid-term | Nothing in the running term | The card already holds the term's key |

The service compares the bridge keys the cards report with Solana's attester set (`bridge.py:
ValidatorBridge.check_attesters`, `attester_plan`) and produces the `SetAttesters` instruction that would fix a
difference. It never sends it: it holds no authority key.

Admission of new validators by stake is **designed only** (the staking list's validator targets; see `oracle.md`).
The committee is fixed by each genesis and the previous term's handover.

### 3.7 Production versus test keys

`genesis.py --validator-keys DIR` (production) asks the holders only for `public` and `grant`; nothing secret enters
the genesis tool or the service. `--test-recipe-validators` (TEST) uses validator keys from a public recipe that
anyone can recompute. Account roots work the same way: production has no recipe roots (`--no-legacy-signing`); every
account slot except slot 0 opens on the chain (section 4.2). Slot 0 is the service's own account; its root key and
bootstrap session key are made from `os.urandom` by each genesis and dropped, so nobody can sign for it. The
production profile check (`service.py`) refuses the TEST switches.

## 4. User accounts

### 4.1 The request envelope

Every request starts with a 104-byte header (`auth_wire.cuh: begin`, `parse`):

| Bytes | Field |
|---|---|
| 0..31 | `pad32("amoeba/tensor/auth/v1")` |
| 32..63 | Chain id: term 1's genesis id of the market chain (`signing_chain`) |
| 64..67 | Kind (u32) |
| 68..71 | Market (u32) |
| 72..75 | Account (u32) |
| 76..79 | Reserved; half of the R commitment (section 4.4) |
| 80..87 | Nonce (u64) |
| 88..95 | Session (u64) |
| 96..99 | Body length (u32) |
| 100..103 | Reserved; other half of the R commitment |

Then the body, a u16 signature length and the signature. The signed bytes are the header and the body. The largest
request is 883 bytes (`MAX_REQUEST_BYTES` = 104 + 64 + 2 + 713). A request's id is
`H(pad32("amoeba/tensor/request/v1") || signed bytes)`.

Because the genesis field is the chain id, a session granted once keeps signing in every later term of that chain.
Replays across terms are stopped by the carried root cursors and session nonce windows.

| Kind | Name | Body | Signed by |
|---|---|---|---|
| 1 | `GRANT` | 32: Ed25519 session key | Root |
| 2 | `REVOKE` | 0 | Root |
| 3 | `TRADE` | 64: limit or cancel | Session |
| 7 | Import | 64: oracle row | Unsigned; checked against the validator's ring (`oracle.md`) |
| 9 | `CASH` | 64: deposit, withdraw, oracle in | Root |
| 10 | `OPEN` | 32: H(Falcon key) | The Falcon key it installs |
| 11 | `KEY` | 481: H(key) and 449 key bytes | Unsigned |
| 12 | Bridge deposit | 64: total, and for an opening deposit H(Falcon key) | Validators' hot keys inside (`bridge.md`) |
| 13 | Transfer credit (shared-USDC builds) | 64: source market, sequence number, amount, the fact's hash, open tag; under the domain `amoeba/xfer/request/v1` | 3 or 4 validators' hot keys inside (`markets.md`) |
| 15 | `GRANT_KEYED` | 64: scheme byte, 31 zeros, key or H(Falcon key) | Root |
| 16 | `SLH_PART` | 32 + piece | Unsigned (it is a signature piece) |
| 17 | `ROOT_CHANGE` | 64: H(new Falcon key) and new SLH key | Root |
| 18 | `OPEN_PAIR` | 64: H(Falcon key) and SLH key | The Falcon key it installs |
| 19 | `WORM_UPLOAD_PART` | 768: next part's id and 736 payload bytes | Unsigned (VM-on builds; `worm.md`) |
| 20 | `WORM_REGISTER` | 64: image's first part id, sub-account | Root |
| 21 | `WORM_CONTROL` | 64: operation, authority, worm id, argument | Root; a session for `PAUSE` |
| 22 | `WORM_TICK` | 64: leader-stamped time | Unsigned; the leader places it |
| 23 | `WORM_FUND` | 64: total (kind 12's form) | Validators' hot keys inside (`bridge.md`) |

Under the authentication domain, kinds 13 and 14 belong to the house market maker's guard and are outside this
document; the transfer credit is a kind 13 under its own domain. Kinds 19 to 23 are the Worm VM v2's (`worm.md`); the
spot market's build also takes kind 23, as an AMBA deposit. `GRANT` and `GRANT_KEYED` need session = nonce. `OPEN`,
`OPEN_PAIR` need session 0 and nonce 0; `KEY` needs session 0 and nonce 0 or 1.

### 4.2 Roots and opening an account

A root key is the account's authority. A genesis can name root keys, or leave slots keyless so that accounts open
on the chain. A Falcon key does not fit one request with its signature, so it arrives first in two unsigned `KEY`
parts (nonce = part index 0 or 1; body = H(key) and key bytes 0..448, then 449..896 and a zero byte). Then `OPEN`
(body H(key)), signed by that key, installs it in an empty slot (`auth.cuh: apply_key`). Refusals take no
position: `KEY_INCOMPLETE` (16) if both parts are not pending, `ACCOUNT_TAKEN` (17) if the slot has a key,
`UNFUNDED` (21) if no deposit funded the slot for that key.

A slot opens only once a deposit funded it. Without that rule an `OPEN` alone would keep a slot for good, so free
requests could take every slot. The funding is an **opening deposit** (`bridge.md`, section 2): a bridge deposit to
the keyless slot that names the key, observed on the key's own Solana recipient while its two `KEY` parts are pending
there. It credits the slot and binds it to that key: the slot's root cursor holds the key's tag
(`auth.cuh: funding_tag`, the hash's first 8 bytes with the low bit set) in its third word, which is a keyed
account's revocation watermark and unused while the slot has no key. It is committed and carried with the cursor.
Then that key's `OPEN` (or `OPEN_PAIR`) applies and sets the word back to 0 (`auth.cuh: open_funded`). Any nonzero
deposit opens; there is no minimum. A slot bound to one key takes no other key's opening deposit (`ACCOUNT_TAKEN`).
Money in a funded slot that never opens stays there, bound to its key, until that key's `OPEN`. A test network's
faucet build (`TC_TEST_FAUCET` and the genesis flag) opens unfunded, as before.

The reference client (`traffic/fixture.py`) derives an account's keys from one 32-byte seed with HKDF-SHA256 and
the labels `amoeba-l1/root/falcon512`, `amoeba-l1/root/slh-dsa-sha2-128s` and `amoeba-l1/session/falcon512/<n>`.
This is a client convention, not a protocol rule.

### 4.3 Sessions

A root grants a session for trading. A session can trade and cancel; it can never move cash. Cash requests are
root-signed.

- **Ed25519 session**: `GRANT` (kind 1) or `GRANT_KEYED` with scheme `0x01`. The key is in the grant.
- **Falcon session**: `GRANT_KEYED` with scheme `0x02`. The 897-byte key arrives first in two `KEY` parts (header
  account = the granting account); the grant consumes them. The state commits `H(key)`; the key bytes live in a
  per-validator side table that is not consensus state (`falcon_key_write`, `falcon_key_read`).

A session request carries a 64-byte signature for an Ed25519 session and a det512 signature for a Falcon session;
anything else is `BAD_SIGNATURE` (6). Only the Falcon branch of `apply_with` checks a Falcon session; the Ed25519
fast paths take Ed25519 sessions only. A grant of an unknown scheme is `SCHEME_REFUSED` (19). The session's scheme
is folded into the state commitment only when it is not Ed25519, so all-Ed25519 states hash as before
(`session_active_word`).

A grant needs a free session slot. When the table is full it reuses the slot of the revoked session granted longest
ago; with none revoked the grant is a market rejection (`NO_FREE_SLOT`): it takes its position, uses its root nonce
and installs nothing. A revoked session is dead for good.

### 4.4 Paired roots (Falcon + SLH-DSA)

**Status: production code; used only by accounts that open with a pair.** A root may be a pair: a Falcon-512 key
and an SLH-DSA-SHA2-128s key. Genesis roots get their SLH halves in an optional section (R x 32 bytes after the
grants); on-chain accounts open with `OPEN_PAIR`. An all-zero SLH half means a Falcon-only root.

Every root-signed request of a paired account needs both signatures over the same request:

1. The request is sent Falcon-signed as usual. Its header's reserved words (bytes 76..79 and 100..103) carry
   `trunc8(H("amoeba-l1/slh-r/v1" || R))`, where R is the first 16 bytes of the SLH-DSA signature (18-byte domain,
   no padding). A Falcon-only root's requests must have both words zero (`MALFORMED` otherwise).
2. If the Falcon signature verifies, the request opens the account's **backup context** (consensus state) and is
   answered `AWAITING_BACKUP`. It takes a position but uses no root nonce and changes nothing else (`backup_open`).
3. The client sends 12 unsigned `SLH_PART` requests (kind 16): nonce = the root request's nonce, session = piece
   index, body = the root request's id then the piece (736, 720 x 6, 640, 624 x 4 bytes: `slh_piece_bytes`). Each
   piece is checked top down against a value already authenticated (`apply_slh_part`,
   `crypto/slh_dsa.cuh` piece API). Piece 0's R must match the commitment. A wrong piece is refused
   (`BAD_SIGNATURE` or `BACKUP_REFUSED` (20)) and changes nothing.
4. When the last piece verifies, the root request applies at that position. The SLH-DSA message is the root
   request's id, with the context string `amoeba-l1 root`.

Passing all 12 piece checks is equivalent to FIPS 205 verification of the whole signature. Only a Falcon-valid
request can open a context, so nobody else can interfere with an account's backup verification unless Falcon is
broken; then the worst they can do is delay root actions.

`ROOT_CHANGE` (kind 17) replaces the pair: the new Falcon key arrives in `KEY` parts first; at its position the slot
names the new pair and every session of the account is revoked. Root nonces continue. The account's bridge
recipient on Solana does not change (`bridge.md`).

The staking pool behind credit names an account by the key its slot's first `OPEN` on any market bound (its bridge
recipient form, so a `ROOT_CHANGE` keeps it); a `POST /v1/stake` request must be signed by the slot's root on a market
where that key is the slot's first key, never by another market's key for the same slot number (`service.py:
Api.stake_signature`).

### 4.5 Scheme deprecation

A market's state holds a set of deprecated schemes, bit `1 << id` (`State.deprecated`): `0x02` for Ed25519, `0x04`
for Falcon (`DEPRECATED_SCHEMES`). Effects (`apply_key`, `apply_with`), all `SCHEME_REFUSED` with no position:

- a deprecated session scheme: its grants and its sessions' requests are refused;
- Falcon deprecated: Falcon-only roots act no more (their funds stay put), `OPEN` and `OPEN_PAIR` are refused, a
  `ROOT_CHANGE` to a Falcon-only pair is refused, and a paired root's request is decided by its SLH-DSA pieces alone.

It is one-way. A set comes from a genesis deprecation section (`DEPRECA1`) or is added at a term end and certified
by the identity keys (section 3.5). The in-stream entry point `auth.cuh: scheme_deprecate` exists but is called by
nothing: no request kind deprecates a scheme mid-term. The production profile in this tree deprecates no scheme, so
Ed25519 sessions are accepted in production.

## 5. Nonces

### 5.1 Root nonces: consecutive

Each account's root requests (grants, revocations, cash, root changes) use consecutive nonces (`Cursor.next`).
A nonce below `next` is `ALREADY_EXECUTED` (14) unless an exact retry is still in the receipt ring (then `RETRY`
with the recorded result, or `NONCE_CONFLICT` (10) for different bytes); a nonce above is `NONCE_GAP` (9). The
cursor also keeps a revocation watermark: a grant whose root nonce is below the latest revocation's is a market
rejection (`GRANT_BEFORE_REVOKE`).

### 5.2 Session nonces: a 64-wide window

Each session keeps a `NonceWindow` (`auth.cuh`): `top` = highest nonce used + 1 (0: none), and a 64-bit `used`
bitmap where bit i means nonce `top - 2 - i` was used (`NONCE_WINDOW` = 64).

| Nonce n | Result |
|---|---|
| `UINT64_MAX` | `NONCE_EXPIRED` (15) |
| `top` = 0, or n >= `top` | Accepted; the window moves up |
| n = `top - 1` | `ALREADY_EXECUTED` |
| 1 <= `top - 1 - n` <= 64, bit clear | Accepted; the bit is set |
| same, bit set | `ALREADY_EXECUTED` |
| `top - 1 - n` > 64 | `NONCE_EXPIRED`: dead for good |

The check runs at execution, in stream order (`window_state`, `window_use`). A skipped nonce never stalls a
session, and nonces do not order a session's own actions: two requests take the order in which they reach the
stream. Refusals take no position and change no bit. A market rejection takes a position and uses its nonce. The
window is consensus state, committed in the authority digest (`AUTHORITY_DOMAIN` `amoeba/tensor/authority/v3`) and
carried across terms in the opening.

## 6. Where verification runs

| Check | Where |
|---|---|
| Request signatures (Ed25519, Falcon, SLH-DSA pieces) | Every validator's execution sink, at ordered admission (`auth.cuh: apply_with`). Fast paths may check Ed25519 earlier; execution decides |
| Hot-key grants | Every card, when a committee description is loaded (`accept_hot_grants`); also the genesis tool and the key holder on the host |
| Votes, receipts, certificates | Every card, against the genesis hot keys |
| Term-end statements (hot key, identity key) | Every card, at the next term's opening check |
| Bridge deposit certificates | Every card, at execution (`bridge_chain.cuh: deposit_refusal`) |
| Bridge release signatures | Solana, by the Ed25519 program and the bridge program's tally; the relayer also pre-checks them |
| Oracle notes | The oracle services on the CPU (`pipe.rs: note_signed`), besides the card's own admission |

## 7. Limits stated plainly

- The key holder's socket is its trust boundary. Any process with the holder's uid can ask for a grant on a new
  configuration and then `issue` the Falcon private key or the bridge secret. Separate hosts and users are the real
  boundary.
- A term's driver process owns the CUDA context that holds the keys and could launch any code in it. A compromised
  validator host is a lying validator; the quorum covers that only if validators are operated independently.
- Falcon key generation runs on the host CPU (there is no Falcon keygen on the card), in locked pages, at the
  holder's start only. With `--card`, each `issue` puts a secret in locked host memory for milliseconds.
- A restart of every key holder at once is a new identity for every validator and a new Solana attester set.
- The validator identity key and the scheme switch are implemented but not enabled by the production profile here.
