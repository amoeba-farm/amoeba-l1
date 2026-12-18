# Worm VM v2 in Core B · CUDA/C++ embedding API (Slices 1-2)

The Rust crate `tensor-worm-vm` module `coreb` is the reference; these headers must
reproduce it byte for byte (WVMCB001, `tensor-worm-vm dump-coreb`). Every function is
`WORM_FN` (host and device), uses no heap and no STL containers, and works on fixed
capacities. Include `coreb/coreb.cuh` for everything.

## Capacities (compile-time, overridable)

| Macro | Default | Meaning |
|---|---:|---|
| `TC_WORM_VM_WORMS` | 80 | registry entries per market (active and paused) |
| `TC_WORM_VM_PARTS` | 1024 | staged upload parts per market (backpressure: STAGING_FULL) |
| `TC_WORM_VM_OWNERS` | 256 | owners with worm-stake funds |
| `TC_WORM_VM_ALLOCS` | 256 | sub-account allocations |
| `TC_WORM_VM_STATE_BYTES` | 524,288 | persistent-state arena (64 x 4 KiB + 16 x 16 KiB) |
| `TC_WORM_VM_WORM_ORDERS` | 64 | ownership index per worm (= Rust `MAX_WORM_ORDERS`) |
| `TC_WORM_VM_BOOK` | 4,096 | orders the tick's working book can hold (>= the market's live orders + 8 x admitted) |

Exceeding the registry, staging, funds or allocation capacity is a refusal with the
reference's code; the working-book and blob capacities are node provisioning (a tick
that does not fit is refused as `Overflow`, the same on every validator built alike).

## Types

- `Bank`: one state bank's v2 state (copied with the bank). Holds the staging table,
  funds, allocations, registry entries (header, owner, sub-account, basis, ownership
  index, state offset/length, code and weights blob references), mark, last tick and
  tape. Code and weights bytes live in `Blobs`, referenced by offset and length.
- `Blobs`: an append-only immutable arena of code and weights bytes shared by all banks
  of a market. Appending never moves a referenced byte; a discarded bank only leaves
  unreferenced bytes behind. `{uint8_t *bytes; uint64_t used, capacity;}`.
- `Funded {int64_t net_lots, collateral;}`; `CbOrder {uint64_t position; uint32_t account;
  uint8_t side; uint16_t tick; uint32_t remaining;}`. (The pinned sink's builds add `Funded::k`
  under `TC_RELIST` and `CbOrder::range` under `TC_RANGES`; the canonical headers carry the same
  guarded fields, so `scripts/worm_vm_pinned_sync.sh` copies them as they are.)
- `SpotTerms {int64_t lo, step, lot; uint32_t house; uint8_t has_house; int64_t bid_max, ask_min;}`:
  a spot section's grid and house (below). Never in a bank, a record or a commitment.
- `Outcome {uint8_t cls, code;}`: class 0 applied/staged, 1 malformed, 2 refused; codes as
  `bundle.rs` (`malformed_code`, `refusal_code`, `tick_refusal_code`). Class 3 (this port
  only) is node provisioning: the blob or state arena, or a placement the market refused
  to append (`P_ORDER_POOL`, unreachable while admission's order capacity is the market's).

## Market view (template parameter `M`)

The tick (its placements included) and PAUSE's cancel-all read and write the enclosing
market only through `M`:

```cpp
K        kind() const;                // by value: FuturesKind{} or SpotKind{terms} (below)
uint64_t executed() const;            void set_executed(uint64_t);
Funded   row(uint32_t account) const; void set_row(uint32_t account, Funded);
uint32_t live() const;                uint32_t capacity() const;   // order pool
template<class F> void each(F f) const;   // f(const CbOrder&) for every live order, any order
bool     find(uint64_t position, uint8_t side, uint16_t tick, CbOrder &out) const;
void     remove(const CbOrder &);         // unlink, keep the account's resting sums
void     set_remaining(const CbOrder &, uint32_t remaining);   // ditto
bool     append(const CbOrder &);         // rest at its level's tail; false: pool full
// For tick_prepare_lanes only: the book in independent parts (the sink: one price level each),
// each_unit(u, f) visiting part u's live orders; every live order in exactly one part.
uint32_t units() const;               template<class F> void each_unit(uint32_t u, F f) const;
```

### The market's kind (docs/worm.md 6.8, registry.rs `Kind`)

`M::kind()` says what the tick's prices, funded views, funding test and fills mean. The tick
stashes it in `Work` at prepare (`kind.stash(w)`; `Work::spot`, scratch) and reads it through the
kind type's static functions, so the phases need no other argument and settle sees prepare's terms
(the caller must not change the market between the phases, as before).

| | `FuturesKind` (every futures market) | `SpotKind{SpotTerms}` (a spot section) |
|---|---|---|
| price of tick t | `t x CO_K` (`t x k` under `TC_RELIST`) | `lo + t x step` |
| a VM limit is on the grid | `price % CO_K == 0` | `price >= lo && (price - lo) % step == 0` |
| `position_lots` (and the auction's position) | `net_lots` | `floor(net_lots / lot)` |
| equity at the mark | `collateral + net_lots x mark_atoms` | `collateral + floor(net_lots x mark_atoms / lot)` |
| the view's `collateral` | `collateral` | the equity |
| a PLACE/MODIFY and the settled book funded | `co_free(net_lots, collateral, agg) >= 0` | `collateral >= lo x bid_lots + step x bid_cost && net_lots >= lot x ask_lots` |
| a fill of n lots for c atoms | `net_lots += n`, `collateral += c` | `net_lots += n x lot`, `collateral += c` |
| `margin_bps` | 1..=10,000 | 10,000 only (else `InvalidInput`) |
| staging also refuses | nothing | the house account's (`has_house`, `house`) intents unless POST_ONLY and bids <= `bid_max`, asks >= `ask_min` |

`FuturesKind`'s functions are today's expressions, so a futures build computes exactly what it did
(the helpers that take the kind as a template argument: `build_snapshot`, `admit`, `stage_intent`,
`stage_all`, `settle_record`, `clear_lanes`). The bank never holds the kind: `register_worm` takes
the spot section's terms as an argument (below).

## Functions

```cpp
void   init(Bank &, const uint8_t chain[32], uint32_t market);
// Opening configuration (genesis or carried): owners' funds and allocations, the mark.
Outcome set_funds(Bank &, uint32_t owner, uint64_t available);
Outcome set_alloc(Bank &, uint32_t sub, uint32_t owner);
void   set_mark(Bank &, uint16_t tick, bool present);

// Kind 19: parse and stage one datagram (header account = the uploader).
Outcome upload(Bank &, const uint8_t *bytes, uint32_t length);
// Kind 20, after the enclosing authentication verified the signer's current root.
Outcome register_worm(Bank &, Blobs &, uint32_t signer, const uint8_t body[64], Funded row,
                      uint32_t live_orders, uint64_t *worm_id, uint32_t *parts);
// The same on a spot section: the peak equity checked is the row valued at the mark's cost (SpotKind).
Outcome register_worm(Bank &, Blobs &, uint32_t signer, const uint8_t body[64], Funded row,
                      uint32_t live_orders, uint64_t *worm_id, uint32_t *parts, const SpotTerms &);
// Kind 21, after authentication under body[1]'s authority. On an applied PAUSE,
// *cancel_sub is the sub-account whose live orders the caller cancels with cancel_all.
Outcome control(Bank &, Blobs &, uint32_t signer, const uint8_t body[64], uint32_t *cancel_sub);
template<class M> uint32_t cancel_all(M &, uint32_t sub_account);

uint32_t active_count(const Bank &);
bool     is_bound(const Bank &, uint32_t account);        // a worm's sub-account
void     subroot(const Bank &, const Blobs &, uint8_t out[32]);   // the kept one when the bank holds it
void     subroot_fresh(const Bank &, uint8_t out[32]);              // always computed
void     manifest_head(const Bank &, uint8_t out[32]);   // sha256(domain || manifest)
uint64_t manifest_length(const Bank &);

// One logical tick in three phases (the VM phase runs one warp per invocation).
struct TickInput { uint64_t tick_id; uint8_t block_hash[32]; uint64_t units; uint16_t margin_bps; };
template<class M> Outcome tick_prepare(Bank &, const Blobs &, const M &, const TickInput &, Work &);
void   tick_invoke(Work &, uint32_t i, Workers);   // i < work.admitted
template<class M> Outcome tick_finish(Bank &, Blobs &, M &, Work &, TickRecord &);  // = settle, then commit
template<class M> Outcome tick_settle(const Bank &, const M &, Work &, TickRecord &); // nothing written
template<class M> Outcome tick_commit(Bank &, M &, Work &, const TickRecord &);       // after an applied settle
// The same prepare and settle on a group of lanes G (rank(), size(), sync(): the sink's first block of
// the walk's grid), the same Work, record and outcome (tick_lanes.cuh says how); LaneWork is their scratch.
template<class M, class G> Outcome tick_prepare_lanes(const Bank &, const Blobs &, const M &, const TickInput &,
                                                      Work &, LaneWork &, const G &);
template<class M, class G> Outcome tick_settle_lanes(const Bank &, const M &, Work &, LaneWork &, TickRecord &,
                                                     const G &);
uint64_t placement_bound(uint64_t units, uint32_t capacity);   // the most orders a tick places

// leaf.cuh (leaf.rs): the leaf at position tick_id + j of a tick's j-th placement (from 1).
void placement_request(uint64_t tick_id, uint32_t j, uint8_t out[32]);
void placement_leaf(uint64_t tick_id, uint32_t j, uint8_t out[32]);
```

`Work` holds the frozen snapshot, account views, invocations, results, the working book
and auction scratch; it is large and lives in global memory (one per market). `tick_finish`
does not change `Bank` or `M` on refusal (`tick_settle` never does; `tick_commit` writes the
settled tick). An applied tick at position P (`M::executed()` + 1 before it) places every
surviving fresh order in the same call (`tick_commit`), the j-th (from 1) appended at position
P + j, and leaves `M::executed()` at P + n (n = `TickRecord::n_placements`): the enclosing
chain gives positions P + 1 .. P + n their leaves (`placement_leaf`, a function of P and j
only) and P the row's own, binding the manifest head after the whole tick. There are no slot
rows (9 December). `TickRecord` serializes to the WVMCB001 tick record.

The bank keeps the active subroot (`kept_subroot`, `kept_ok`): `tick_commit` keeps the tick
record's, `init`, an applied `register_worm` and an applied `control` drop it, and `subroot`
returns it while kept (the seal reads it at every state root). It is never serialized.

WVMCB001's op 17 (SPOT) switches the replayed market to a spot section (and back at RESET):
`coreb_selftest.cu` then runs every phase through `AsSpot`, the same market with `SpotKind`.

`coreb_selftest.cu --lanes N`, `--compare K` and `--synthetic T` check the lanes against
WVMCB001 and against the one-thread phases (host threads as lanes); `--gpu --lanes` runs them
on one block of 128 threads.

## Carrying a bank (Slice 3, `carry.cuh`)

A bank crosses a checkpoint or a term as its v2 section (layout in `carry.cuh`'s header
comment; the Python codec is `tests/testnet/cb/pinned/bundle/driver/worm_vm_section.py`):
the carried manifest, the market's v2 words and every referenced blob once per hash.
Staged parts are term-local and not carried.

```cpp
struct CarryWords { uint64_t units, mark_n; uint32_t margin_bps; };   // the State's, beside the bank
struct CarryScratch;                                    // blob tables (caller's: global memory on a device)
// put_manifest(s, b, chain, carried): chain in place of the bank's (null: its own); carried:
// no staged part. put_manifest(s, b) is manifest.rs encode, as before.
void     carried_head(const Bank &, const uint8_t *chain, uint8_t out[32]);
template<class S> bool put_section(S &, const Bank &, const Blobs &, const CarryWords &, CarryScratch &);
uint64_t section_length(const Bank &, const Blobs &, const CarryWords &, CarryScratch &);  // 0: refused
// 0, or X_* (carry.cuh): every check, blobs verified and appended once, the carried head
// re-hashed; then the bank takes `chain`. Offsets are rebuilt, never read from the copy.
uint32_t install_section(Bank &, Blobs &, const uint8_t *section, uint64_t n, uint32_t market,
                         uint64_t executed, const uint8_t chain[32], CarryWords &, uint8_t head[32],
                         CarryScratch &);
```

`scripts/worm_vm_carry_check.sh` is its host test (round trips and refusals).
