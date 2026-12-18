# Worm VM v2 Python SDK

The SDK builds Worm VM upload images using the Python 3 standard library. From the repository root, run the following to compile a two-layer market maker and a decision tree.

```sh
cd tensor
PYTHONPATH=worm_vm_sdk python3 -B - <<'PY'
from pathlib import Path
from worm_sdk import compile_mlp_market_maker, compile_tree_strategy

# Example public owner ID and funded ledger values for this market.
registration = dict(owner_account=bytes(range(32)), staked_amba=100_000,
                    peak_equity=5_000_000, tick_size=2000)
layers = [
    ([[1., 0., 0., 0.], [-1., 0., 0., 0.], [0., 0.5, -0.25, 1.]], "GELU", None),
    ([[1., -1., 0.5], [-1., 1., -0.5]], "TANH", None),
]
Path("maker.wvm").write_bytes(compile_mlp_market_maker(layers, softmax=True, worm_id=8, **registration))

tree = {"feature": 0, "threshold": -1, "left": {"leaf": -1},
        "right": {"feature": 0, "threshold": 0, "left": {"leaf": 0}, "right": {"leaf": 1}}}
Path("tree.wvm").write_bytes(compile_tree_strategy([tree], worm_id=9, **registration))
PY

cargo build -p tensor-worm-vm --locked
target/debug/tensor-worm-vm verify maker.wvm
target/debug/tensor-worm-vm run maker.wvm --mid 200000 --spread 4000 --imbalance 32768 --ticks 3
target/debug/tensor-worm-vm verify tree.wvm
target/debug/tensor-worm-vm run tree.wvm --mid 200000 --imbalance -32768 --position 2 --collateral 10000
```

Registration checks the public owner ID, locked stake and opening equity against the authenticated ledger. Supply the funded account’s actual values when registering either image.

### Features and model inputs

| Index | Context value | MLP input | Tree input |
|---|---|---|---|
| 0 | Displayed book imbalance, Q16 | Divide by 2048 toward zero (±32 at full imbalance) | Raw Q16 |
| 1 | Spread | Quote atoms | Quote atoms |
| 2 | Position | Signed lots | Signed lots |
| 3 | Mid minus oracle mark | Quote atoms | Quote atoms |

The compilers clamp these features to signed i8 for MLPs and signed i32 for trees. Each dense layer has one weight row per output and one column per input. Supply a list or an array with a `.tolist()` method. Integer matrices contain prequantized i8 values and default to shift zero. For a nonzero float matrix, the compiler chooses the largest shift from 0 through 31 for which the scaled peak fits 127. It uses shift zero for all-zero matrices and peaks above 127. It scales by that power of two, rounds ties to even, and clips to [−127, 127]. A shift override changes the VM's right shift after accumulation. Each layer takes one of RELU, GELU, SILU, SIGMOID, or TANH.

The first two output scores control the bid and ask. A single output uses complementary buckets for the two sides and requires softmax to be disabled. Each side quotes one to four lots at an offset of four to one ticks from mid, where `tick_size` gives quote atoms per tick (default 1). Both strategies round an off-grid mid down for bids and up for asks before applying the offset, clamping to the first and last positive representable grid prices. Quotes are post-only with client IDs 1 and 2. On a snapshot with open orders, the MLP first cancels these IDs. Its first eight state bytes hold the little-endian tick count, also returned at HALT.

Trees use integer thresholds and leaf scores. A feature equal to its threshold goes left. Supply one tree or a list of trees, each with at most 16 split decisions per path. The strategy cancels both quote IDs, then places one post-only bid for a positive sum or one post-only ask for a negative sum. A zero sum leaves just the cancels. HALT returns the sum.

### On the AMBA spot market

A worm on the AMBA spot section ([worm.md](../release/docs/worm.md#68-on-the-amba-spot-market)) reads the same
context. Its prices are USDC atoms a lot at the grid's ticks, `lo + t × step`, and a limit off the grid is refused
when it is staged. `POSITION_LOTS` is the AMBA the sub-account holds in lots and is never negative. `COLLATERAL` and
`EQUITY` are its USDC plus that AMBA at the mark. The mark is the grid price nearest the section's last Meteora sample.

The compilers round to multiples of `tick_size` counted from 0. They quote on a spot grid only when `tick_size` is
the grid's `step` and `lo` is a multiple of it. Otherwise use an image whose prices are `lo + t × step`:
`tensor-worm-vm coreb-image --spot LO:STEP` builds the test quoter that way. A `ROLL` can change `lo` and `step`. The
worm's resting orders move with the grid, but its next quotes must follow the new grid.

Registration names a sub-account that holds the worm's USDC and AMBA. The owner's stake is AMBA in its own row: send
`CASH` op 15 `STAKE` before `WORM_REGISTER`, and op 16 `UNSTAKE` to take available stake back. Both go through
`POST /v1/l1/submit`, as the v2 requests do.

### Assembling a custom image

```python
from worm_sdk import CTX, STATE, WormAsm, pack_image

a = WormAsm().load_const64(1, STATE)
a.emit("LD64", 0, 14, CTX.POSITION_LOTS).emit("JZ", 0, "done")
a.emit("ST64", 1, 0, 0).label("done").emit("HALT")
image = pack_image(a, worm_id=10, state_len=8)
```

`emit` takes the operands in §4 field order. For example, a load takes destination, base, byte offset. A store takes base, source, byte offset. Jumps take a forward label or a displacement in words from the next instruction. `load_const64` accepts signed i64 values and unsigned 64-bit bit patterns. `pack_image` accepts a `WormAsm` or raw code bytes, an optional weights blob, and header fields as keyword arguments. Both compilers accept the same header keywords. [Worm VM v2 specification in brief](../release/docs/worm.md)

### Reading simulator output

`verify` prints a JSON summary and exits nonzero on an invalid image. `run` starts with zero persistent state and a synthetic book at mid 100, spread 2, balanced depth, flat position, and collateral 10000. Imbalance is in [−65536, 65536]. At either endpoint the book is one-sided and requires zero spread. The default spread also drops to zero at the lowest and highest valid mids. Supplied prices must yield positive, representable levels.

The JSON `ticks` array contains one VM invocation per tick, starting at 1. State carries forward, including rollback on a fault. Market and account inputs stay fixed apart from the tick number. The mark equals mid, equity equals collateral, and the book has no orders from this worm. The simulator reports emitted intents before auction processing. Numeric status, action, side and flags use their wire values (0 = OK, 1 = PLACE, 2 = CANCEL, side 0 = bid, side 1 = ask, flag 1 = post-only). The leaf hashes the supplied header and that tick's persistent state.
