#!/usr/bin/env python3
"""Independent model of the chunked price-level commitment (format B, label v3;
docs/markets.md). Plain hashlib and struct, on top of
commitment_v2_model.py's encoders (accounts leaves, the state-tree node hash and the
RFC 6962 tree, all unchanged). It never consumes a hash the GPU produced, except to
compare with it.

  python3 chunked_levels_model.py                 the hand-specified examples against
                                                  tests/vectors/chunked-levels-v3.json
  python3 chunked_levels_model.py --write         writes that file (new vectors only)
  python3 chunked_levels_model.py --dumps <dir>   checks every card dump in <dir>
                                                  (node_stages_gpu.py NSK_DUMP: ns_root4's
                                                  root, ns_ref_root4's root, the state)
  python3 chunked_levels_model.py --card-fixture <out> <label>=<dump> ...
                                                  writes a new card fixture (text): the
                                                  books, balances, header and the card's root
The examples are also checked against the Rust model's file model/vectors/chunked-levels-v3.txt
(when it exists) and the card fixture tests/vectors/chunked-levels-v3-card.txt.
"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commitment_v2_model as v2  # noqa: E402
from commitment_v2_model import GROUP, TICKS, ORDERS, ACCOUNTS, sha, domain  # noqa: E402

CHUNK = 32
CHK = domain("amoeba/tensor/level-chunk/v3")
QND = domain("amoeba/tensor/queue-node/v3")
LV3 = domain("amoeba/tensor/levels-leaf/v3")
MK3 = domain("amoeba/tensor/market-state/v3")
ZERO = bytes(32)
VECTORS = Path(__file__).resolve().parent / "vectors" / "chunked-levels-v3.json"
RUST_VECTORS = Path(__file__).resolve().parents[1] / "model" / "vectors" / "chunked-levels-v3.txt"
CARD = Path(__file__).resolve().parent / "vectors" / "chunked-levels-v3-card.txt"


def chunk_digest(side, price, index, records):
    """records: [(position, account, remaining)], 1 to CHUNK of them, queue order."""
    assert 1 <= len(records) <= CHUNK
    data = CHK + struct.pack("<IIII", side, price, index, len(records))
    for position, account, remaining in records:
        data += struct.pack("<QII", position, account, remaining)
    return sha(data)


def qnode(left, right):
    return sha(QND + left + right)


def queue_tree(digests):
    """RFC 6962's shape (split at the largest power of two below the count) with QND nodes."""
    if len(digests) == 1:
        return digests[0]
    split = 1 << ((len(digests) - 1).bit_length() - 1)
    return qnode(queue_tree(digests[:split]), queue_tree(digests[split:]))


def chunks(orders):
    return [orders[i:i + CHUNK] for i in range(0, len(orders), CHUNK)]


def queue_root(side, price, orders):
    """A level's value: the zero hash for an empty level."""
    if not orders:
        return ZERO
    return queue_tree([chunk_digest(side, price, c, recs) for c, recs in enumerate(chunks(orders))])


def levels_leaf(side, group, book):
    data = LV3 + struct.pack("<II", side, group)
    for price in range(group * GROUP, (group + 1) * GROUP):
        orders = book.get((side, price), [])
        data += struct.pack("<I", len(orders)) + queue_root(side, price, orders)
    return sha(data)


def market_root(market, executed, digest, balances, book, live=None):
    """As commitment_v2_model.market_root, with the v3 level leaves and the v3 market domain."""
    accounts = [v2.accounts_leaf(g, balances) for g in range(ACCOUNTS // GROUP)]
    sides = [[levels_leaf(side, g, book) for g in range(TICKS // GROUP)] for side in range(2)]
    if live is None:
        live = sum(len(orders) for orders in book.values())
    return sha(MK3 + struct.pack("<IQ", market, executed) + digest +
               struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               v2.tree_hash(accounts) + v2.tree_hash(sides[0]) + v2.tree_hash(sides[1]))


# ---- Format B: the node's market root and state root with chunked levels -------------
# format_b_model.py defines B's market root "b1": format 2's
# fields without the digest, over v2's level leaves, and the state root "b1" over it.
# B with chunked levels takes new labels for both, so a b1 root and a b2 root never meet:
#   market root b2 = SHA-256("market-state/b2" || market u32 || executed u64 ||
#                    TICKS, ORDERS, ACCOUNTS, GROUP, live u32 || accounts || bids || asks)
#                    with the v3 level leaves (everything else as b1)
#   state root b2  = SHA-256("auth-state/b2" || genesis || market root b2 || authority)

MKB2 = domain("amoeba/tensor/market-state/b2")
AUTHB2 = domain("amoeba/tensor/auth-state/b2")
VECTORS_B2 = Path(__file__).resolve().parent / "vectors" / "chunked-levels-b2.json"
RUST_VECTORS_B2 = Path(__file__).resolve().parents[1] / "model" / "vectors" / "chunked-levels-b2.txt"


def market_root_b_form(market, executed, balances, book, leaf, label, live=None):
    """B's market hash over the given level-leaf function and label."""
    accounts = [v2.accounts_leaf(g, balances) for g in range(ACCOUNTS // GROUP)]
    sides = [[leaf(side, g, book) for g in range(TICKS // GROUP)] for side in range(2)]
    if live is None:
        live = sum(len(orders) for orders in book.values())
    return sha(label + struct.pack("<IQ", market, executed) + struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               v2.tree_hash(accounts) + v2.tree_hash(sides[0]) + v2.tree_hash(sides[1]))


def market_root_b2(market, executed, balances, book, live=None):
    return market_root_b_form(market, executed, balances, book, levels_leaf, MKB2, live)


def state_root_b2(genesis, market_hash, authority_hash):
    return sha(AUTHB2 + genesis + market_hash + authority_hash)


def examples_b2():
    genesis = bytes([0xA5]) * 32
    deep = book_of({(1, 513): 2000, (0, 512): 65, (1, 520): 32, (0, 3): 1})
    bal = {1: (-3, 300), 2: (3, -300)}
    ex = {
        "MARKET_B2_GENESIS": market_root_b2(0, 0, {}, {}),
        "MARKET_B2_TWO_ASKS": market_root_b2(0, 2, {}, {(1, 100): [(1, 1, 3), (2, 2, 4)]}),
        "MARKET_B2_DEEP": market_root_b2(3, 2100, bal, deep),
    }
    ex["STATE_B2_DEEP"] = state_root_b2(genesis, ex["MARKET_B2_DEEP"], sha(b"authority"))
    return {k: v.hex() for k, v in ex.items()}


def b2_checks():
    """b2 against b1: b2 with v2's leaves and b1's label is format_b_model's market_root_b
    (checked when format_b_model.py is importable)."""
    book = {(1, 100): [(1, 1, 3), (2, 2, 4)], (0, 99): [(3, 4, 5)]}
    b2 = market_root_b2(1, 3, {1: (1, -100)}, book)
    b1_form = market_root_b_form(1, 3, {1: (1, -100)}, book, v2.levels_leaf, domain("amoeba/tensor/market-state/b1"))
    assert b2 != b1_form
    try:
        import format_b_model as fb  # noqa: F401
    except ImportError:
        return "SKIPPED: format_b_model.py not importable"
    assert fb.market_root_b(1, 3, {1: (1, -100)}, book) == b1_form, "b1's form reproduced"
    assert fb.state_root_b(bytes(32), b1_form, bytes(32)) != state_root_b2(bytes(32), b1_form, bytes(32))
    return "b1 form equals format_b_model.market_root_b"


# ---- Chunked levels with collateral: market-state/c2 (docs/state-commitments.md) ----
# Collateral (TC_COLLATERAL) gives format B's header the market's total collateral and
# 32-byte account rows (market-state/c1, accounts-leaf/c1); chunked levels give it the v3
# level leaves (market-state/b2). Both on: market-state/c2 =
#   SHA-256("market-state/c2" || market u32 || executed u64 || total_collateral u64 ||
#           TICKS, ORDERS, ACCOUNTS, GROUP, live u32 || accounts (c1 leaves) ||
#           bids || asks (v3 leaves))
# c1's header with b2's level leaves; the state root keeps b2's label (auth-state/b2). Each
# single-switch form (b1, b2, c1) is unchanged.
MKC2 = domain("amoeba/tensor/market-state/c2")
ACC_C1 = domain("amoeba/tensor/accounts-leaf/c1")
VECTORS_C2 = Path(__file__).resolve().parent / "vectors" / "chunked-levels-c2.json"
RUST_VECTORS_C2 = Path(__file__).resolve().parents[1] / "model" / "vectors" / "chunked-levels-c2.txt"


def accounts_leaf_c1(group, rows):
    """commitment/market.cuh accounts_leaf under TC_COLLATERAL: rows {account: (net_lots i64,
    collateral i64, sent u64, received u64)}."""
    data = ACC_C1 + struct.pack("<I", group)
    for account in range(group * GROUP, (group + 1) * GROUP):
        data += struct.pack("<qqQQ", *rows.get(account, (0, 0, 0, 0)))
    return sha(data)


def market_root_c2(market, executed, total, rows, book, live=None):
    accounts = [accounts_leaf_c1(g, rows) for g in range(ACCOUNTS // GROUP)]
    sides = [[levels_leaf(side, g, book) for g in range(TICKS // GROUP)] for side in range(2)]
    if live is None:
        live = sum(len(orders) for orders in book.values())
    return sha(MKC2 + struct.pack("<IQQ", market, executed, total) +
               struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               v2.tree_hash(accounts) + v2.tree_hash(sides[0]) + v2.tree_hash(sides[1]))


def examples_c2():
    """GENESIS and TWO_ASKS are what tests/chunked_levels.cu builds on the device under
    TC_COLLATERAL (accounts 1 and 2 funded with 10^9 each before the two asks of
    MARKET_B2_TWO_ASKS; resting orders leave the rows unchanged); DEEP is b2's deep book with
    rows that carry every field."""
    genesis = bytes([0xA5]) * 32
    deep = book_of({(1, 513): 2000, (0, 512): 65, (1, 520): 32, (0, 3): 1})
    rows = {1: (-3, 1_000_000_300, 5, 7), 2: (3, 999_999_700, 0, 1_000)}
    funded = {1: (0, 10**9, 0, 0), 2: (0, 10**9, 0, 0)}
    ex = {
        "MARKET_C2_GENESIS": market_root_c2(0, 0, 0, {}, {}),
        "MARKET_C2_TWO_ASKS": market_root_c2(0, 2, 2 * 10**9, funded, {(1, 100): [(1, 1, 3), (2, 2, 4)]}),
        "MARKET_C2_DEEP": market_root_c2(3, 2100, 2_000_000_000, rows, deep),
    }
    ex["STATE_C2_DEEP"] = state_root_b2(genesis, ex["MARKET_C2_DEEP"], sha(b"authority"))
    return {k: v.hex() for k, v in ex.items()}


def c2_checks():
    """c2 differs from b2 and from c1's form over the same state; zero total and zero rows
    still differ from b2 (the label)."""
    book = {(1, 100): [(1, 1, 3), (2, 2, 4)]}
    c2 = market_root_c2(0, 2, 0, {}, book)
    assert c2 != market_root_b2(0, 2, {}, book), "c2 is not b2"
    c1_form = sha(domain("amoeba/tensor/market-state/c1") + struct.pack("<IQQ", 0, 2, 0) +
                  struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, 2) +
                  v2.tree_hash([accounts_leaf_c1(g, {}) for g in range(ACCOUNTS // GROUP)]) +
                  v2.tree_hash([v2.levels_leaf(0, g, book) for g in range(TICKS // GROUP)]) +
                  v2.tree_hash([v2.levels_leaf(1, g, book) for g in range(TICKS // GROUP)]))
    assert c2 != c1_form, "c2 is not c1"
    assert market_root_c2(0, 2, 1, {}, book) != c2, "the total is bound"
    assert market_root_c2(0, 2, 0, {5: (0, 0, 0, 1)}, book) != c2, "received is bound"
    return "c2 differs from b2 and c1, binds the total and every row field"


# ---- A resting order's place in its queue ------------------------------------------

def queue_path(index, digests):
    """The audit path of chunk `index` among `digests` (RFC 6962 section 2.1.1), leaf first."""
    if len(digests) == 1:
        return []
    split = 1 << ((len(digests) - 1).bit_length() - 1)
    if index < split:
        return queue_path(index, digests[:split]) + [queue_tree(digests[split:])]
    return queue_path(index - split, digests[split:]) + [queue_tree(digests[:split])]


def queue_from_path(digest, index, count, path):
    """Recomputes the queue root from one chunk's digest and its path (RFC 9162, "Verifying an Inclusion Proof")."""
    if count == 1:
        assert not path
        return digest
    split = 1 << ((count - 1).bit_length() - 1)
    if index < split:
        return qnode(queue_from_path(digest, index, split, path[:-1]), path[-1])
    return qnode(path[-1], queue_from_path(digest, index - split, count - split, path[:-1]))


def order_proof(side, price, orders, rank):
    """What proves orders[rank]'s place: its chunk's records (it is record rank % 32 of
    them), the chunk's index, the level's count and the chunk's path in the queue tree."""
    c = rank // CHUNK
    digests = [chunk_digest(side, price, i, recs) for i, recs in enumerate(chunks(orders))]
    return {"chunk": c, "records": chunks(orders)[c], "count": len(orders), "path": queue_path(c, digests)}


def verify_order(side, price, proof, qroot):
    recs = proof["records"]
    d = chunk_digest(side, price, proof["chunk"], recs)
    n = (proof["count"] + CHUNK - 1) // CHUNK
    want = min(CHUNK, proof["count"] - CHUNK * proof["chunk"])
    return len(recs) == want and queue_from_path(d, proof["chunk"], n, proof["path"]) == qroot


# ---- Device bytes ------------------------------------------------------------------

AT = dict(at_digest=0, at_executed=32, at_market=40, at_live=48, at_levels=64, at_orders=64 + 16 * TICKS,
          at_accounts=64 + 16 * TICKS + 24 * ORDERS, order_size=24)


def root_of_state(raw):
    market, executed, digest, live, balances, book = v2.parse_market(raw, **AT)
    return market_root(market, executed, digest, balances, book, live), book


def check_dumps(folder):
    files = sorted(Path(folder).glob("*.bin"))
    bad = 0
    for f in files:
        raw = f.read_bytes()
        gpu, ref, state = raw[:32], raw[32:64], raw[64:]
        mine, book = root_of_state(state)
        depth = max((len(v) for v in book.values()), default=0)
        multi = sum(1 for v in book.values() if len(v) > CHUNK)
        partial = sum(1 for v in book.values() if len(v) % CHUNK)
        ok = gpu == mine and ref == mine
        bad += not ok
        print(json.dumps({"file": f.name, "pass": ok, "gpu": gpu == mine, "ref": ref == mine, "root": mine.hex(),
                          "levels": len(book), "max_depth": depth, "multi_chunk_levels": multi,
                          "partial_chunk_levels": partial}))
    print(json.dumps({"files": len(files), "failures": bad}))
    return bad == 0 and len(files) > 0


def write_card_fixture(out, pairs):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"FAIL: {out} exists; fixtures are never rewritten")
    lines = ["# Card states and the v3 roots the A100 computed for them (ns_root4 = ns_ref_root4),",
             "# from node_stages_gpu.py NSK_DUMP files. Rows: cell, head (market executed digest live),",
             "# bal (account lots cash, nonzero only), ord (side price position account remaining, head first),",
             "# root (the card's), end."]
    for pair in pairs:
        label, path = pair.split("=", 1)
        raw = Path(path).read_bytes()
        gpu, ref, state = raw[:32], raw[32:64], raw[64:]
        assert gpu == ref
        market, executed, digest, live, balances, book = v2.parse_market(state, **AT)
        lines.append(f"cell {label}")
        lines.append(f"head {market} {executed} {digest.hex()} {live}")
        for a in sorted(balances):
            lines.append(f"bal {a} {balances[a][0]} {balances[a][1]}")
        for (side, price) in sorted(book):
            for position, account, remaining in book[(side, price)]:
                lines.append(f"ord {side} {price} {position} {account} {remaining}")
        lines.append(f"root {gpu.hex()}")
        lines.append("end")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def read_card_fixture(path):
    cells, cur = [], None
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        if f[0] == "cell":
            cur = {"label": f[1], "balances": {}, "book": {}}
        elif f[0] == "head":
            cur["head"] = (int(f[1]), int(f[2]), bytes.fromhex(f[3]), int(f[4]))
        elif f[0] == "bal":
            cur["balances"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f[0] == "ord":
            cur["book"].setdefault((int(f[1]), int(f[2])), []).append((int(f[3]), int(f[4]), int(f[5])))
        elif f[0] == "root":
            cur["root"] = bytes.fromhex(f[1])
        elif f[0] == "end":
            cells.append(cur)
    return cells


def check_card_fixture(path):
    cells = read_card_fixture(path)
    for c in cells:
        market, executed, digest, live = c["head"]
        got = market_root(market, executed, digest, c["balances"], c["book"], live)
        if got != c["root"]:
            raise SystemExit(f"FAIL: card cell {c['label']}")
    return len(cells)


# ---- Hand-specified examples -------------------------------------------------------

# ---- Settlement under b2 (model/vectors/settlement-b2.txt, the Rust model's) ----------------
SETTLE_B2 = Path(__file__).resolve().parents[1] / "model" / "vectors" / "settlement-b2.txt"
SETTLE_V2 = Path(__file__).resolve().parents[1] / "model" / "vectors" / "settlement-v2.txt"
MARKET_CLOSED_B = domain("amoeba/tensor/market-closed/b1")


def check_settlement_b2():
    """Recompute every closed line of the Rust model's settlement-b2.txt: the b2 market root
    of the case's rows (settlement-v2.txt's row lines) and an empty book, then
    market-closed/b1 over it; the deep line over MARKET_B2_DEEP's book. Returns the count."""
    rows, case = {}, None
    for line in SETTLE_V2.read_text().splitlines():
        if line.startswith("case "):
            case = line.split()[1]; rows[case] = {}
        elif line.startswith("row "):
            _, a, lots, cash = line.split(); rows[case][int(a)] = (int(lots), int(cash))
    checked = 0
    for line in SETTLE_B2.read_text().splitlines():
        if line.startswith("case "):
            case = line.split()[1]
        elif line.startswith(("closed ", "deep ")):
            f = dict(kv.split("=") for kv in line.split()[1:])
            if line.startswith("closed "):
                events = sha(b"settlement-v2 events " + case.encode())
                state = market_root_b2(int(f["market"]), int(f["executed"]), rows[case], {}, 0)
            else:
                events = sha(b"settlement-b2 deep events")
                deep = book_of({(1, 513): 2000, (0, 512): 65, (1, 520): 32, (0, 3): 1})
                state = market_root_b2(3, 2100, {1: (-3, 300), 2: (3, -300)}, deep)
            root = sha(MARKET_CLOSED_B + state + struct.pack("<Q", int(f["n"])) + events)
            if (state.hex(), root.hex(), events.hex()) != (f["state"], f["root"], f.get("events", events.hex())):
                raise SystemExit(f"FAIL: settlement-b2.txt {line[:40]}... differs from this model")
            checked += 1
    return checked


def book_of(depths):
    """{(side, price): count}: orders with positions numbered across the book."""
    book, pos = {}, 1
    for (side, price), count in depths.items():
        book[(side, price)] = [(pos + i, 1 + (pos + i) % 7, 10 + i) for i in range(count)]
        pos += count
    return book


def examples():
    stream = sha(b"stream")
    ex = {}
    ex["CHUNK_ONE"] = chunk_digest(1, 513, 0, [(1, 1, 3)])
    ex["QUEUE_EMPTY"] = queue_root(1, 513, [])
    for n in (1, 31, 32, 33, 64, 65, 2000, 4096):
        ex[f"QUEUE_{n}"] = queue_root(1, 513, book_of({(1, 513): n})[(1, 513)])
    ex["MARKET_GENESIS"] = market_root(0, 0, stream, {}, {})
    ex["MARKET_TWO_ASKS"] = market_root(0, 2, stream, {}, {(1, 100): [(1, 1, 3), (2, 2, 4)]})
    ex["MARKET_DEEP"] = market_root(3, 2100, stream, {1: (-3, 300), 2: (3, -300)},
                                    book_of({(1, 513): 2000, (0, 512): 65, (1, 520): 32, (0, 3): 1}))
    return {k: v.hex() for k, v in ex.items()}


def self_checks():
    # the GPU's bottom-up odd-carry rounds equal RFC 6962's split rule
    import hashlib
    for n in range(1, 200):
        ds = [hashlib.sha256(bytes([i % 256, i // 256])).digest() for i in range(n)]
        w = list(ds)
        while len(w) > 1:
            w = [qnode(w[i], w[i + 1]) if i + 1 < len(w) else w[i] for i in range(0, len(w), 2)]
        assert w[0] == queue_tree(ds), n
    # every order's proof verifies; a wrong index or a dropped record does not
    orders = book_of({(1, 513): 100})[(1, 513)]
    q = queue_root(1, 513, orders)
    for rank in range(100):
        p = order_proof(1, 513, orders, rank)
        assert verify_order(1, 513, p, q) and len(p["path"]) == 2
    p = order_proof(1, 513, orders, 40)
    assert not verify_order(1, 513, dict(p, chunk=0), q)
    p = order_proof(1, 513, orders, 99)
    assert not verify_order(1, 513, dict(p, records=p["records"][:-1]), q)
    # v3 never equals v2 on the same state
    book = {(1, 100): [(1, 1, 3), (2, 2, 4)]}
    assert market_root(0, 2, ZERO, {}, book) != v2.market_root(0, 2, ZERO, {}, book)


def main():
    args = sys.argv[1:]
    if args and args[0] == "--dumps":
        return 0 if check_dumps(args[1]) else 1
    if args and args[0] == "--card-fixture":
        write_card_fixture(args[1], args[2:])
        return 0
    self_checks()
    got = examples()
    got_b2 = examples_b2()
    got_c2 = examples_c2()
    if args and args[0] == "--write":
        wrote = 0
        for path, values in ((VECTORS, got), (VECTORS_B2, got_b2), (VECTORS_C2, got_c2)):
            if path.exists():
                print(f"kept {path} (vectors are never rewritten)")
                continue
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(values, indent=1, sort_keys=True) + "\n")
            print(f"wrote {path}")
            wrote += 1
        return 0
    if json.loads(VECTORS_B2.read_text()) != got_b2:
        raise SystemExit("FAIL: chunked-levels-b2.json differs")
    want = json.loads(VECTORS.read_text())
    if want != got:
        raise SystemExit(f"FAIL: {[k for k in got if want.get(k) != got[k]]}")
    if json.loads(VECTORS_C2.read_text()) != got_c2:
        raise SystemExit("FAIL: chunked-levels-c2.json differs")
    extra = [b2_checks(), c2_checks()]
    if RUST_VECTORS_C2.exists():
        rust = dict(line.split() for line in RUST_VECTORS_C2.read_text().splitlines() if line and not line.startswith("#"))
        if rust != got_c2:
            raise SystemExit("FAIL: the Rust model's c2 vectors differ")
        extra.append("the Rust model's c2 vectors equal")
    else:
        extra.append(f"SKIPPED: {RUST_VECTORS_C2} missing")
    if RUST_VECTORS_B2.exists():
        rust = dict(line.split() for line in RUST_VECTORS_B2.read_text().splitlines() if line and not line.startswith("#"))
        if rust != got_b2:
            raise SystemExit("FAIL: the Rust model's b2 vectors differ")
        extra.append("the Rust model's b2 vectors equal")
    else:
        extra.append(f"SKIPPED: {RUST_VECTORS_B2} missing")
    if RUST_VECTORS.exists():
        rust = dict(line.split() for line in RUST_VECTORS.read_text().splitlines() if line and not line.startswith("#"))
        if rust != got:
            raise SystemExit(f"FAIL: the Rust model's vectors differ: {[k for k in got if rust.get(k) != got[k]]}")
        extra.append("the Rust model's vectors equal")
    else:
        extra.append(f"SKIPPED: {RUST_VECTORS} missing")
    if SETTLE_B2.exists():
        extra.append(f"the Rust model's settlement-b2 closed roots equal ({check_settlement_b2()})")
    else:
        extra.append(f"SKIPPED: {SETTLE_B2} missing")
    if CARD.exists():
        extra.append(f"{check_card_fixture(CARD)} card cells match")
    else:
        extra.append(f"SKIPPED: {CARD} missing")
    print(f"chunked levels v3: {len(got)} vectors match, self-checks pass; " + "; ".join(extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
