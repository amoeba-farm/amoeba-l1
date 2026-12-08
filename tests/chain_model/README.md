# Chained-voting model

An executable model of chained (three-chain) HotStuff voting, the rule set
that is built but not in production (`tensor/release/docs/consensus.md`). It runs on the VM in plain Python (standard library only).

**It is a model of the protocol's rules, not a CPU path of the chain.**
Signatures are abstract: the model records who signed which statement.
Execution is a list of request ids. State commitments are the event lists
themselves. Nothing here is fed to the GPU build or read from it. Python was
chosen over Rust because the model changes as the specification is read, and
traces have to be easy to read. About 13,000 model steps a second on one core
is enough for millions of steps in a few minutes on two or three cores.

## Running it

```bash
python3 tests/chain_model.py --quick                  # under a minute
python3 tests/chain_model.py --long --jobs 2 --seeds 1000 --steps 1000
python3 tests/chain_model.py --scenarios              # directed scenarios
python3 tests/chain_model.py --variants               # broken rules, each must be caught
python3 tests/chain_model.py --exhaustive --depth 7 --max-states 150000
python3 tests/chain_model.py --replay tests/chain_model/traces/scenario-hijack-literal.json --narrate
python3 tests/chain_model.py --scenario "halt withheld literal"
```

`--jobs` is capped at 3, because the VM is shared. The exit status is 0 when
every must-pass check passes, every expected failure fails, and every broken
variant is caught.

## Files

| File | What it holds |
|---|---|
| `model.py` | nodes, certificates, validators, the journal, the network, the rules |
| `checker.py` | the properties (P1 to P12, S2, L1 to L3), checked on every step or at the end |
| `explore.py` | seeded random runs, the "faults stop" phase, trace minimisation, replay, the bounded exhaustive search |
| `scenarios.py` | directed scenarios: the faults found and the GPU build's scenario list |
| `variants.py` | broken rules, each with the property predicted to catch it (committed before the first run) |
| `traces/` | minimised, replayable traces (JSON: configuration and actions) |

## What it models

- **Validators** with stake weights. A quorum is weight above 2W/3. One to
  three markets per validator.
- **Nodes:** market, regime, view, parent, events, position, term and tenure
  start. Term and tenure start come from §4.2's formula, computed from the
  parent. `TENURE_POSITIONS` is a parameter, set small (2 or 3) to force
  handoffs.
- **The schedule:** equal turns, or weighted by listing a validator more
  often.
- **Rounds and votes:** one vote per validator per view (`CHAIN` phase).
  Certificates are signer sets.
- **The §4.1 rules:** highest QC, lock, commit on a direct three-chain, and
  the safe-node rule with the leader check.
- **The proposal rule, quiet markets, the decision broadcast,** and its
  retransmission by idle validators.
- **The speculative bound Wm:** the leader executes only while Em − Cm < Wm,
  and a node holds at most H events. The defaults are H = 2 and Wm = 8, the
  same 4 × H ratio as 128 = 4 × 32.
- **The journal:** every vote, proposal, timeout, new-view report and
  decision is staged as a record. It is published only when its market's
  acknowledgement arrives. One flush writes for every market, and each market
  is acknowledged separately. A market's acknowledgements can be withheld.
- **Crashes** lose volatile state. Any prefix of the unacknowledged records
  may still reach the disk. A restart replays the journal and resends the
  newest journaled vote, as `resume_output` does.
- **Three cursors:** Em, Cm and Pm. Cumulative Falcon checkpoints are signed
  over the durably committed node. Pm is computed by §2.6's rule.
- **Halt evidence, the HALT record, fallback to F,** and the Falcon-only
  regime (as a regime number, with the term counted from F).
- **The sunset** as a request whose commit sets the switch view, plus §4.6's
  rule on fast-key QCs after the switch.
- **The network:** delay, loss, duplication and any reordering, all chosen by
  the scheduler.
- **Byzantine validators:**
  - `vote_any` votes for everything, several times in one view;
  - `equiv_prop` proposes two nodes in one view to two halves;
  - `withhold` never votes;
  - `stale` proposes on an older certificate whenever the term formula names
    it leader for that parent;
  - `stall` proposes only empty nodes;
  - `mute` never proposes;
  - `silent` sends nothing.
- **An adversary that forges Ed25519** (§2.10), in directed scenarios only.
  Its runs are left out of P1, because forgery is outside the fault model.

## Readings

Where the specification leaves a choice, the model names it:

- **`pacemaker="literal"`:** the specification as written.
  - A timeout carries only its view.
  - The highest QC moves only when a proposal is accepted.
  - After a TC, each validator computes the next leader from its own highest
    QC and sends that leader a new-view report.
  - Any proposal whose leader check passes may be voted for.
- **`pacemaker="fixed"`:** the wording the report proposes.
  - Timeouts carry the signer's highest QC and highest TC, and receivers
    adopt them.
  - A TC names the highest QC among its signers.
  - The leader after TC(v) is computed from that QC.
  - A proposal whose justify is not from view v − 1 must carry TC(v − 1) and
    justify with the TC's QC.
  - Followers refuse an empty node unless its chain still holds uncommitted
    events.
  - The highest TC is journaled with every record.
- **`readings={"qc_commit"}`** (the default): the leader applies the lock and
  commit rules to a QC it assembles, as §4.5's table says. Without it, a
  commit happens only when a proposal is accepted (§4.1's words).
- **`pm_clamp`:** a validator's Pm never runs past its own Cm (proposed). The
  literal reading lets it run ahead (finding F5).
- **`sunset_rule` and `halt_rule`:** "literal" or "fixed", as in the report.

The random explorer runs only under the "fixed" readings, because the literal
ones fail within a few hundred steps (findings F1 to F3).

## What it does not model

- Cryptography, the byte formats, `node_id` hashing, the GPU, GPUNetIO, timing
  and throughput.
- **Receipts and arrival logs**, so receipts per term (§4.2) are not checked.
- **Execution semantics:** results, rejections and state roots. Requests are
  opaque ids.
- **History availability.** Any node, and the QC its proposal carried, can be
  fetched when it is referenced. Tree capacity (B = 16) is not checked.
- **Timers as durations.** In the "faults stop" phase a timer fires only when
  the network is quiet. That stands for timeouts longer than any message
  delay after GST. Growing waits are not modelled.
- **Stake, slashing, configurations,** the stake stream and the 2.13 client
  path.
- **Discarding covered certificates** (§4.7).
- **The restart new-view of the Falcon-only regime** (§2.11): the regime's
  first view is agreed through ordinary timeouts. Fallback scenarios are
  directed, not random.
- **Byzantine weight at or above a third:** its only use is the forged-branch
  scenarios.
- **Liveness under a Byzantine leader that trickles one event per round.** In
  the model the tenure ends after a few positions, so the 2^20 case is argued
  in the report, not checked.
