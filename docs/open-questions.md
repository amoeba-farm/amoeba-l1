# Open questions

This page lists product and protocol questions that are not yet decided, and questions from earlier design notes
that production has since settled. A question is listed as open only when the code does not answer it. Where a
behaviour in production is a placeholder rather than a chosen rule, this page says so.

Section 1 is what production has settled. Sections 2 to 8 are open.

## 1. Settled by what production does

| Earlier question | What production does |
|---|---|
| How the committee orders and finalizes requests | Per market and per term, a fixed leader (role 0) places requests into ranges; validators sign PREPARE and COMMIT votes; a quorum by weight certifies. See [consensus.md](consensus.md) |
| Leader rotation at every decision | Replaced. The leader is fixed for a term. A lost leader ends the term, and the next term starts fresh |
| All validators and the client in one GPU kernel | Replaced. Each validator is its own process on its own card; validators can run on separate hosts |
| Which scheme signs votes | Ed25519 hot keys, granted per term by each validator's Falcon-512 root key on its card. Result certificates use the same hot keys |
| Where validator keys come from | Key holders generate them from `getrandom()`, keep them in locked memory or on the card, and never write them to disk. See [runtime.md](runtime.md) |
| The order of unrelated requests | Arrival order at the term's leader. No timestamp, request field or stake affects it |
| Commitment format | State and receipt roots as specified in [state-commitments.md](state-commitments.md); result certificates bind both |
| Retention of retry receipts and the old fixed history tables | Replaced by terms: each term carries the committed state forward in its opening; the range ring reuses range slots within a term; nonces and session tables carry across terms |
| How long a session grant lasts | Until its root revokes it. Sessions and nonce windows carry from term to term |
| Durability before voting | No disk on the voting path. Votes, bodies and checkpoints are written in the background. A validator that loses its memory does not vote again in that term |
| Where the oracle runs | On the CPU, in one service per validator, by design. Cards import only the values they need, each checked against the validator's own import ring. See [oracle.md](oracle.md) |
| Who decides a challenged oracle value | The council named in genesis was dropped: the fallback value comes from stakers. See [oracle.md](oracle.md) |
| Settlement window and pass | The CPU decides the settled value; the card pays every account in one pass given that value. See [markets.md](markets.md) |
| Collateral | Funded collateral per market account, checked on the card. See [markets.md](markets.md) |
| The test faucet | Compiled out of production (`TC_TEST_FAUCET=0`) |
| Whether a worm's model is consensus | It is not, in the live design. Only its quotes are, through an exact guard. See [worm.md](worm.md) |
| Whether worms run on the leader | They do not. Each slot runs on one home follower |
| Whether a worm reads proposed (uncommitted) state | Not in production. The switch `TC_WORM_PROPOSED` exists and is off |

## 2. Consensus and the committee

- **Leader change within a term.** There is none. A leader that fails ends the term, and the market waits for the
  service to start the next one. Whether to add in-term view changes, and with what timers, is open.
- **Follower catch-up within a term.** Followers ask again for lost messages, but a follower that falls far
  behind is not guaranteed to catch up before the term ends.
- **Stake-weighted committee.** Production weights are fixed at 1, 1, 1, 1 (quorum 3 of 4). How stake sets
  voting power, and the hand-off of a changed committee at a term boundary under stake, are open. The mechanism
  for naming the next validator set in the term-end statement exists; the rules for choosing it do not.
- **Outside validators.** The first release is for verification: reading the code, rebuilding, replaying.
  Admitting validators run by others is a later track.
- **Post-quantum status of votes and certificates.** Root keys are Falcon-512 and the validator identity has an
  SLH-DSA key, but votes and result certificates are Ed25519. Whether and how to move them is open.
- **Holding a leader to its order.** The leader signs evidence of where requests arrived. Whether misordering
  should be a provable fault with a consequence is open; today it is evidence only.

## 3. Durability, recovery and operations

- **Losing the term's exports.** Recovery from background checkpoints is a manual fallback and can lose decisions
  served as final after the checkpoint. Whether to make recovery automatic, and how to bound that loss, is open.
- **A market halts on a mismatch.** Two validators exporting different states at one position halts the market
  until an operator acts. What an operator may do then, and with whose authority, is not specified.
- **Re-anchoring a chain.** The service can open a new chain from a state that cannot be proven to continue the
  old one (`--reanchor-chain`). When that is acceptable, and how users are told, is open.
- **Clock.** The host clock stands in for each validator's own clock, and the chain has no agreed time. The
  tolerance for leader-stamped time is a parameter without a chosen value.

## 4. Ordering, admission and overload

- **Fees.** There are none.
- **Ingress allowances.** The design reference describes stake-based allowances with an unstaked floor. None is
  built. Today a leader with no room for a request answers `TC/api-busy/v1` and the client retries.
- **Abuse protection for open clients.** The leader accepts requests from any address. Protection against
  floods from unauthenticated sources is a separate, open decision.

## 5. Markets and matching

- **Self-trades** are allowed by the core matcher. Whether to prevent them is open.
- **Matching rule.** Matching is price-time FIFO. Whether to add the curve-based ("spline") liquidity of the
  earlier design is open.
- **Cross-market dependencies.** Each market is its own chain. Whether proceeds that are not yet final in one
  market may be spent in another, and under what bound, is open.
- **Market parameters.** Tick grid, lot value and collateral constants are per-chain terms fixed at the first
  term. How a chain's terms may change later is not specified.

## 6. Staking and economics

These are open, and none is built beyond what [bridge.md](bridge.md) and [markets.md](markets.md) describe:

- What staked AMBA backs, and whether delegators' principal is exposed to market-making losses.
- What counts as distributable profit, when it is recognized, and who absorbs losses first.
- Delegation shares, rounding, and how rewards are paid.
- Unbonding periods and slashing: amounts, attribution to past terms, and what happens to slashed stake (the
  design says it is held and never paid out).
- Stake valuation and utilization limits.

## 7. Worm (maker slots)

The direction for staked slots is chosen in outline: slot 0 is the house worm's; an owner above a slot minimum
gets a slot while the GPU budget has room; a higher stake displaces the lowest when full; guard limits and the
compute budget follow stake; slot stake is not pledged against losses; multi-market reads are free and quotes stay
in one market; slots are numbered by stake rank after slot 0. None of it is built. Still open:

- The amounts: slot minimum, rates, budget per unit of stake, epoch length.
- How profit is defined before delegation to slot stakers, and penalties.
- Take-over when a slot's home validator is silent. The home is fixed today.
- Whether a leader that omits or delays sections should face a consequence.
- When and how the Worm VM v2 (an integer VM run by every validator) is connected to the chain, and how it
  relates to the guarded live design. See [worm.md](worm.md).
- A time-based staleness bound for quotes needs agreed time, which does not exist.

## 8. Networking and release

- **GPUNetIO.** The GPU does not drive the NIC; a host UDP bridge moves bytes. Moving to GPUNetIO on physical NICs
  is deferred. Physical NIC behaviour, PCIe visibility and GPUDirect RDMA have not been validated.
- **Reproducible bundle.** The gaps are listed in [building.md](building.md): symbol names that depend on an
  absolute path, a marker that names its source as free text and stamps a build time, unpinned host compilers,
  and no published hashes for the production configuration.
- **Public replay verifier.** Planned, not built.
- **One kernel source tree.** The two module trees disagree on five shared files. Merging them is planned.
- **Market terms are not certified.** A market's terms (`lo`, `value_per_tick`, `k`) reach the card as genesis
  "economics" words from the manifest. They are not in the network field, the opening hash, the export or the
  state root, so a verifier cannot learn them from certified data, except the Final root's `k`, value and `s`.
  Binding them into the genesis commitment is open. See [state-commitments.md](state-commitments.md).
- **Compact trades after the first term.** `TC/api-pack/v1` rebuilds requests with the term's genesis id rather
  than the chain id. By reading the code, compact trades would be refused `WRONG_GENESIS` in every term after
  the first. This has not been run. The gateway sends `TC/api-order/v1` only.

## 9. Trust in the operator today

The cards check consensus, signatures and execution. They do not yet protect against whoever runs the service
and builds each term's genesis. Today one operator runs all four validators. These are the places that operator
is trusted:

- **Term lineage.** The opening check verifies the previous term's signatures against the committee the proof
  names, but does not tie that committee to the real previous term. A term-end statement also names no unique
  successor term. A genesis builder could start a term from a fabricated or repeated lineage. A verifier that
  chains term-end statements from the chain's first term detects this; the cards do not.
- **Key custody.** Validator secrets are protected from other users on a host, not from the key holder's own
  user (see [keys-and-identity.md](keys-and-identity.md)).
- **Oracle inputs.** The batch former's events for non-user identities are not signature-checked, and services
  take users' oracle calls and deposits from the gateway's feed (see [oracle.md](oracle.md)).
- **Credit pool.** The pool's log is written by the gateway and is not signed by stakers.
- **Term changes.** One validator's damaged or differing export stops a market at the term change, instead of
  being outvoted.
- **The bridge program's authority.** One key can upgrade the Solana program and replace its attester set (see
  [bridge.md](bridge.md)).
