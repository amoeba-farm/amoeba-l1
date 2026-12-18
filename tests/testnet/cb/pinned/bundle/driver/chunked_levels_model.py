#!/usr/bin/env python3
"""Independent model of the chunked price-level commitment (format B, label v3;
docs/state-commitments.md). Plain hashlib and struct, on top of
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
# In a checkout this bundled copy uses the same independent vectors as the
# top-level test model. A standalone driver can carry its own vectors beside it.
TESTS = Path(__file__).resolve().parent
if not (TESTS / "vectors").is_dir() and TESTS.parts[-5:] == ("testnet", "cb", "pinned", "bundle", "driver"):
    TESTS = TESTS.parents[4]
VECTORS = TESTS / "vectors" / "chunked-levels-v3.json"
RUST_VECTORS = TESTS.parent / "model" / "vectors" / "chunked-levels-v3.txt"
CARD = TESTS / "vectors" / "chunked-levels-v3-card.txt"


def chunk_digest(side, price, index, records):
    """records: [(position, account, remaining)], 1 to CHUNK of them, queue order."""
    assert 1 <= len(records) <= CHUNK
    data = CHK + struct.pack("<IIII", side, price, index, len(records))
    for record in records:
        data += struct.pack("<QIII" if len(record) == 4 else "<QII", *record)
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
# format_b_model.py (kept outside this tree) defines B's market root "b1": format 2's
# fields without the digest, over v2's level leaves, and the state root "b1" over it.
# B with chunked levels takes new labels for both, so a b1 root and a b2 root never meet:
#   market root b2 = SHA-256("market-state/b2" || market u32 || executed u64 ||
#                    TICKS, ORDERS, ACCOUNTS, GROUP, live u32 || accounts || bids || asks)
#                    with the v3 level leaves (everything else as b1)
#   state root b2  = SHA-256("auth-state/b2" || genesis || market root b2 || authority)

MKB2 = domain("amoeba/tensor/market-state/b2")
AUTHB2 = domain("amoeba/tensor/auth-state/b2")
VECTORS_B2 = TESTS / "vectors" / "chunked-levels-b2.json"
RUST_VECTORS_B2 = TESTS.parent / "model" / "vectors" / "chunked-levels-b2.txt"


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
    (checked when format_b_model.py is importable: it is kept outside this tree)."""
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
VECTORS_C2 = TESTS / "vectors" / "chunked-levels-c2.json"
RUST_VECTORS_C2 = TESTS.parent / "model" / "vectors" / "chunked-levels-c2.txt"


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


# ---- Capped ranges: market-state/r1 (docs/markets.md, "Capped ranges") ----
# TC_RANGES (c2's build plus ranges) commits each account's range word, the order's pad encoding
# (lo | (T - hi) << 16; 0 is [0, T]), under a fourth tree of ACCOUNTS / GROUP leaves; the c1 rows,
# their leaves and the three c2 trees keep their bytes:
#   ranges-leaf/r1 = SHA-256("ranges-leaf/r1" || group u32 || 16 x range u32), or RANGES_ZERO_LEAF
#                    (32 zero bytes, nothing hashed) when the group's 16 words are all zero
#   market-state/r1 = SHA-256("market-state/r1" || market u32 || executed u64 || total_collateral u64 ||
#                     [credit_owner u32, credit_limit/short_d/short_r u64] || [oracle_in/out u64] || [xh (32)] ||
#                     range_Ed u64 || range_Eu u64 || sigma u32 || spread_bps u32 || pool u32 ||
#                     TICKS, ORDERS, ACCOUNTS, GROUP, live u32 || accounts || bids || asks || ranges)
# (commitment/market.cuh ranges_leaf, hash_r1_header). range_Ed and range_Eu are the pool's two exposure words
# (rules v3). The reserved premium and the `ranged` count are
# functions of the book and the ranges and are not committed. TC_RANGES=0 keeps c2 byte for byte.
MKR1 = domain("amoeba/tensor/market-state/r1")
RANGES_R1 = domain("amoeba/tensor/ranges-leaf/r1")
RANGES_ZERO_LEAF = ZERO
VECTORS_R1 = TESTS / "vectors" / "chunked-levels-r1.json"
RANGE_T = 1023


def range_word(lo, hi):
    """The pad encoding of [lo, hi] (traffic/range_book.py pad_of)."""
    return 0 if (lo, hi) == (0, RANGE_T) else lo | (RANGE_T - hi) << 16


def ranges_leaf_r1(group, ranges):
    """ranges {account: range word u32}; an absent account is 0 ([0, T])."""
    words = [ranges.get(account, 0) for account in range(group * GROUP, (group + 1) * GROUP)]
    if not any(words):
        return RANGES_ZERO_LEAF
    return sha(RANGES_R1 + struct.pack("<I", group) + struct.pack(f"<{GROUP}I", *words))


def market_root_r1(market, executed, total, rows, book, ranges, range_ed, range_eu, sigma, spread_bps, pool,
                   live=None, *, credit=None, oracle_cash=None, transfer=None):
    accounts = [accounts_leaf_c1(g, rows) for g in range(ACCOUNTS // GROUP)]
    sides = [[levels_leaf(side, g, book) for g in range(TICKS // GROUP)] for side in range(2)]
    words = [ranges_leaf_r1(g, ranges) for g in range(ACCOUNTS // GROUP)]
    if live is None:
        live = sum(len(orders) for orders in book.values())
    header = struct.pack("<IQQ", market, executed, total)
    if credit is not None:
        header += struct.pack("<IQQQ", *credit)
    if oracle_cash is not None:
        header += struct.pack("<QQ", *oracle_cash)
    if transfer is not None:
        if len(transfer) != 32:
            raise ValueError("transfer commitment must be 32 bytes")
        header += transfer
    return sha(MKR1 + header +
               struct.pack("<QQIII", range_ed, range_eu, sigma, spread_bps, pool) +
               struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               v2.tree_hash(accounts) + v2.tree_hash(sides[0]) + v2.tree_hash(sides[1]) + v2.tree_hash(words))


def claims_leaf_r1(group, claims):
    rows = bytearray(64 * GROUP)
    for offset in range(GROUP):
        for slot, pad, lots in claims.get(group * GROUP + offset, ()):
            struct.pack_into('<Ii', rows, 64 * offset + 8 * slot, pad, lots)
    return sha(domain('amoeba/tensor/ranges-leaf/r1') + struct.pack('<I', group) + rows) if any(rows) else ZERO


def market_claims_root_r1(market, executed, total, rows, book, claims, base, exposure, sigma, spread_bps, pool,
                   live=None, *, order_ranges=None, credit=None, oracle_cash=None, transfer=None):
    accounts = [accounts_leaf_c1(g, rows) for g in range(ACCOUNTS // GROUP)]
    pads = dict(order_ranges or {})
    ranged = {key: [(*record, pads.pop(record[0], 0)) for record in records] for key, records in book.items()}
    if pads:
        raise ValueError('range pad without resting order')
    sides = [[levels_leaf(side, g, ranged) for g in range(TICKS // GROUP)] for side in range(2)]
    leaves = [claims_leaf_r1(g, claims) for g in range(ACCOUNTS // GROUP)]
    if live is None:
        live = sum(map(len, book.values()))
    header = struct.pack('<IQQ', market, executed, total)
    if credit is not None:
        header += struct.pack('<IQQQ', *credit)
    if oracle_cash is not None:
        header += struct.pack('<QQ', *oracle_cash)
    if transfer is not None:
        if len(transfer) != 32:
            raise ValueError('transfer commitment must be 32 bytes')
        header += transfer
    return sha(domain('amoeba/tensor/market-state/r1') + header +
               struct.pack('<qQIII', base, exposure, sigma, spread_bps, pool) +
               struct.pack('<5I', TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               b''.join(v2.tree_hash(group) for group in (accounts, *sides, leaves)))


def claim_root_checks():
    p, q = range_word(100, 500), range_word(200, 700)
    claims = {2: [[1, p, 1], [7, q, -2]]}
    book = {(1, 500): [(11, 2, 1), (12, 2, 3)]}

    def root(c=claims, pads=None, base=1000, exposure=1100):
        return market_claims_root_r1(1, 12, 0, {}, book, c, base, exposure, 14, 25, 3,
                              order_ranges={11: p, 12: q} if pads is None else pads)

    actual = root()
    vectors = json.loads((VECTORS.parent / 'chunked-levels-r1-claims.json').read_text())
    assert actual.hex() == vectors['MARKET_R1_TWO_CLAIMS']
    assert claims_leaf_r1(0, claims).hex() == vectors['CLAIMS_GROUP_0']
    assert claims_leaf_r1(1, claims) == ZERO
    assert all(mutated != actual for mutated in (root({2: [[0, p, 1], [7, q, -2]]}),
               root({2: [[1, p, 1], [7, q, 2]]}), root(pads={11: q, 12: p}), root(base=999), root(exposure=1099)))
    return 'multi-claim r1 slot indices, signed lots, order ranges, base and interior maximum bound'


def examples_r1():
    """GENESIS: an empty market with no pool configured; RANGED: c2's DEEP state with three ranged
    accounts (two in one leaf, one alone in another), two exposure words and a pool; WHOLE: the same with
    every range [0, T] (zero words: every ranges leaf is the zero leaf)."""
    genesis = bytes([0xA5]) * 32
    deep = book_of({(1, 513): 2000, (0, 512): 65, (1, 520): 32, (0, 3): 1})
    rows = {1: (-3, 1_000_000_300, 5, 7), 2: (3, 999_999_700, 0, 1_000), 40: (0, 5_000_000_000, 0, 0)}
    ranges = {1: range_word(100, 900), 2: range_word(400, 1023), 17: range_word(0, 700)}
    ed, eu = 3 * 400, 3 * (RANGE_T - 900)
    ex = {
        "MARKET_R1_GENESIS": market_root_r1(0, 0, 0, {}, {}, {}, 0, 0, 0, 0, 0xFFFFFFFF),
        "MARKET_R1_RANGED": market_root_r1(3, 2100, 7_000_000_000, rows, deep, ranges, ed, eu, 20, 50, 40),
        "MARKET_R1_WHOLE": market_root_r1(3, 2100, 7_000_000_000, rows, deep, {}, 0, 0, 20, 50, 40),
    }
    ex["STATE_R1_RANGED"] = state_root_b2(genesis, ex["MARKET_R1_RANGED"], sha(b"authority"))
    return {k: v.hex() for k, v in ex.items()}


def r1_checks():
    """r1 against a hand-built hashlib computation (its own RFC 6962 tree and its own leaf bytes, none of
    this module's encoders for the ranges tree or the header), then what it binds: every range word, both
    exposure words, sigma, spread_bps, pool and the label; a zero group is the zero leaf; c2 is unchanged by any of it."""
    import hashlib

    def h(data):
        return hashlib.sha256(data).digest()

    def label(name):
        return name.encode().ljust(32, b"\0")

    def tree(leaves):  # RFC 6962 section 2.1, merkle-node/v2 nodes
        if len(leaves) == 1:
            return leaves[0]
        k = 1 << ((len(leaves) - 1).bit_length() - 1)
        return h(label("amoeba/tensor/merkle-node/v2") + tree(leaves[:k]) + tree(leaves[k:]))

    book = {(1, 100): [(1, 1, 3), (2, 2, 4)], (0, 99): [(3, 4, 5)]}
    rows = {1: (2, 10**9, 0, 0), 2: (-2, 10**9, 0, 0), 4: (0, 10**9, 0, 0), 33: (5, 7, 0, 0)}
    ranges = {1: 100 | (1023 - 900) << 16, 2: 0, 4: 7, 33: 50 << 16}  # 2 is [0, T]: group 0 still holds two words
    ed, eu, sigma, spread, pool = 2 * 100 + 5 * 0, 2 * (1023 - 1023) + 7, 20, 50, 9
    leaves = []
    for g in range(ACCOUNTS // GROUP):
        words = [ranges.get(a, 0) for a in range(16 * g, 16 * g + 16)]
        leaves.append(h(label("amoeba/tensor/ranges-leaf/r1") + g.to_bytes(4, "little") +
                        b"".join(w.to_bytes(4, "little") for w in words)) if any(words) else bytes(32))
    c2 = market_root_c2(0, 5, 3 * 10**9 + 7, rows, book)
    # c2's preimage is the label, the header and three roots: r1 swaps the label, inserts the range words after
    # the total and appends the ranges root. Rebuild c2's roots from its pieces to reuse them in the hand form.
    accounts = v2.tree_hash([accounts_leaf_c1(g, rows) for g in range(ACCOUNTS // GROUP)])
    sides = [v2.tree_hash([levels_leaf(side, g, book) for g in range(TICKS // GROUP)]) for side in range(2)]
    sizes = b"".join(x.to_bytes(4, "little") for x in (TICKS, ORDERS, ACCOUNTS, GROUP, 3))
    head = (0).to_bytes(4, "little") + (5).to_bytes(8, "little") + (3 * 10**9 + 7).to_bytes(8, "little")
    assert h(label("amoeba/tensor/market-state/c2") + head + sizes + accounts + sides[0] + sides[1]) == c2, "c2 pieces"
    hand = h(label("amoeba/tensor/market-state/r1") + head + ed.to_bytes(8, "little") + eu.to_bytes(8, "little") +
             sigma.to_bytes(4, "little") +
             spread.to_bytes(4, "little") + pool.to_bytes(4, "little") + sizes + accounts + sides[0] + sides[1] +
             tree(leaves))
    r1 = market_root_r1(0, 5, 3 * 10**9 + 7, rows, book, ranges, ed, eu, sigma, spread, pool)
    assert r1 == hand, "r1 equals the hand-built hashlib computation"
    credit = (3, 9876543210, 0, 0)
    oracle_cash = (12345678901, 4321)
    xh = h(b"transfer section")
    extra = (credit[0].to_bytes(4, "little") +
             b"".join(w.to_bytes(8, "little") for w in (*credit[1:], *oracle_cash)) + xh)
    ranged_header = struct.pack("<QQIII", ed, eu, sigma, spread, pool)
    combined = h(label("amoeba/tensor/market-state/r1") + head + extra + ranged_header + sizes +
                 accounts + sides[0] + sides[1] + tree(leaves))
    assert combined == market_root_r1(0, 5, 3 * 10**9 + 7, rows, book, ranges, ed, eu, sigma, spread, pool,
                                      credit=credit, oracle_cash=oracle_cash, transfer=xh)

    assert ranges_leaf_r1(1, {}) == bytes(32) and ranges_leaf_r1(2, ranges) == h(
        label("amoeba/tensor/ranges-leaf/r1") + (2).to_bytes(4, "little") + bytes(4) + (50 << 16).to_bytes(4, "little") +
        bytes(56)), "a zero group is the zero leaf; a nonzero one hashes its group and words"
    assert r1 != c2 and market_root_r1(0, 5, 3 * 10**9 + 7, rows, book, {}, 0, 0, 0, 0, 0) != c2, "r1 is not c2"
    assert market_root_r1(0, 5, 3 * 10**9 + 7, rows, book, ranges, eu, ed, sigma, spread, pool) != r1, "Ed, Eu ordered"
    for i, (kw, value) in enumerate((("ranges", {**ranges, 4: 8}), ("ranges", {**ranges, 1000: 1}), ("ed", ed + 1),
                                     ("eu", eu + 1), ("sigma", 21), ("spread", 51), ("pool", 10))):
        args = {**dict(ranges=ranges, ed=ed, eu=eu, sigma=sigma, spread=spread, pool=pool), kw: value}
        assert market_root_r1(0, 5, 3 * 10**9 + 7, rows, book, args["ranges"], args["ed"], args["eu"], args["sigma"],
                              args["spread"], args["pool"]) != r1, f"change {i} ({kw}) is bound"
    assert market_root_c2(0, 5, 3 * 10**9 + 7, rows, book) == c2, "c2 unchanged"
    return "r1 equals a hand-built hashlib root; binds every range word, Ed, Eu, sigma, spread, pool; zero leaf; c2 unchanged"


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
    """Recomputes the queue root from one chunk's digest and its path (RFC 9162: verifying an inclusion proof)."""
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
SETTLE_B2 = TESTS.parent / "model" / "vectors" / "settlement-b2.txt"
SETTLE_V2 = TESTS.parent / "model" / "vectors" / "settlement-v2.txt"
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
    got_r1 = examples_r1()
    if args and args[0] == "--write":
        wrote = 0
        for path, values in ((VECTORS, got), (VECTORS_B2, got_b2), (VECTORS_C2, got_c2), (VECTORS_R1, got_r1)):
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
    if json.loads(VECTORS_R1.read_text()) != got_r1:
        raise SystemExit("FAIL: chunked-levels-r1.json differs")
    extra = [b2_checks(), c2_checks(), r1_checks(), claim_root_checks()]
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
